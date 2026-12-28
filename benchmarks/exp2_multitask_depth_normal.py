#!/usr/bin/env python3
"""Experiment 2: Multi-Task Dense 3D Geometry (Metric Depth + Surface Normals + Human Mask).

Backbone: Pretrained ConvNeXt-Small-FPN (or ResNet50-FPN) with unified multi-scale FPN decoder
and 3 dense prediction heads:
  - Metric Depth Head (positive log-depth -> meters, supervised with SILog + L1 + multi-scale gradient loss)
  - Surface Normal Head (L2-normalized 3D unit vector, supervised with 1 - cos_sim + angular L1 loss)
  - Human Mask Head (binary logit, supervised with BCE + Soft Dice loss)

Ablation Modes (--modes):
  - depth_only    : Single-task depth baseline
  - normal_only   : Single-task surface normal baseline
  - depth_normal  : Joint Depth + Normals
  - multitask_all : Joint Depth + Normals + Human Mask (quantifies multi-task 3D geometric synergy!)

Generalization Protocol:
  Train on Daylight / Scene-A (EXO) -> Evaluate separately on:
    1. in_domain_val
    2. cross_scene (unseen Scene-B Daylight EXO)
    3. cross_lighting_sunset
    4. cross_lighting_night
    5. cross_view_ego (Egocentric POV)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

os.environ.setdefault("TORCH_HOME", str(SUITE_ROOT / ".cache/torch"))

from common.datasets import GTA6MVBenchDataset, discover_gta6_records
from common.metrics import SegMetricAccumulator, compute_depth_metrics, compute_normal_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiScaleEncoder(nn.Module):
    """Multi-scale feature extractor using cached torchvision ConvNeXt-Small or ResNet50."""

    def __init__(self, backbone: str = "convnext_small"):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "convnext_small":
            net = torchvision.models.convnext_small(weights="DEFAULT")
            f = net.features
            self.stage1 = nn.Sequential(f[0], f[1])  # stride 4, 96
            self.stage2 = nn.Sequential(f[2], f[3])  # stride 8, 192
            self.stage3 = nn.Sequential(f[4], f[5])  # stride 16, 384
            self.stage4 = nn.Sequential(f[6], f[7])  # stride 32, 768
            self.out_channels = [96, 192, 384, 768]
        elif backbone == "resnet50":
            net = torchvision.models.resnet50(weights="DEFAULT")
            self.stage1 = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            self.stage2 = net.layer2
            self.stage3 = net.layer3
            self.stage4 = net.layer4
            self.out_channels = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        return [c1, c2, c3, c4]


class MultiTaskGeometryFPN(nn.Module):
    """Unified FPN for dense Metric Depth + Surface Normals + Human Mask."""

    def __init__(self, backbone: str = "convnext_small", fpn_dim: int = 192, min_depth: float = 0.1, max_depth: float = 80.0):
        super().__init__()
        self.encoder = MultiScaleEncoder(backbone)
        chs = self.encoder.out_channels
        self.laterals = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1) for c in chs])
        self.smooths = nn.ModuleList([
            nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.GroupNorm(16, fpn_dim), nn.GELU())
            for _ in chs
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 4, fpn_dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.GELU(),
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.GroupNorm(16, fpn_dim),
            nn.GELU(),
        )
        self.depth_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        self.normal_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(fpn_dim // 2, 3, 1),
        )
        self.mask_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        self.min_depth = min_depth
        self.max_depth = max_depth

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, w = x.shape[-2:]
        feats = self.encoder(x)
        ps = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(len(ps) - 2, -1, -1):
            ps[i] = ps[i] + F.interpolate(ps[i + 1], size=ps[i].shape[-2:], mode="bilinear", align_corners=False)
        ps = [sm(p) for sm, p in zip(self.smooths, ps)]
        target_sz = ps[0].shape[-2:]
        up = [ps[0]] + [F.interpolate(p, size=target_sz, mode="bilinear", align_corners=False) for p in ps[1:]]
        shared = self.fuse(torch.cat(up, dim=1))

        raw_d = self.depth_head(shared)
        raw_d = F.interpolate(raw_d, size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        log_min = float(np.log(self.min_depth))
        log_max = float(np.log(self.max_depth))
        depth = torch.exp(log_min + torch.sigmoid(raw_d) * (log_max - log_min))

        raw_n = self.normal_head(shared)
        raw_n = F.interpolate(raw_n, size=(h, w), mode="bilinear", align_corners=False)
        normal = F.normalize(raw_n, p=2, dim=1, eps=1e-6)

        mask_logit = self.mask_head(shared)
        mask_logit = F.interpolate(mask_logit, size=(h, w), mode="bilinear", align_corners=False)[:, 0]

        return {"depth": depth, "normal": normal, "mask_logit": mask_logit}


def silog_grad_depth_loss(pred: torch.Tensor, gt: torch.Tensor, min_d: float = 0.1, max_d: float = 80.0) -> torch.Tensor:
    valid = (gt >= min_d) & (gt <= max_d) & torch.isfinite(gt)
    if valid.sum() < 16:
        return pred.sum() * 0.0
    p = torch.clamp(pred[valid], min_d, max_d)
    g = gt[valid]
    log_diff = torch.log(p) - torch.log(g)
    silog = torch.sqrt(torch.clamp((log_diff ** 2).mean() - 0.85 * (log_diff.mean() ** 2), min=1e-6))
    l1_rel = (torch.abs(p - g) / g).mean()
    lp = torch.log(torch.clamp(pred, min_d, max_d))
    lg = torch.log(torch.clamp(gt, min_d, max_d))
    vx = valid[:, :, 1:] & valid[:, :, :-1]
    vy = valid[:, 1:, :] & valid[:, :-1, :]
    gx = torch.abs((lp[:, :, 1:] - lp[:, :, :-1]) - (lg[:, :, 1:] - lg[:, :, :-1]))
    gy = torch.abs((lp[:, 1:, :] - lp[:, :-1, :]) - (lg[:, 1:, :] - lg[:, :-1, :]))
    grad_loss = (gx[vx].mean() if vx.any() else 0.0) + (gy[vy].mean() if vy.any() else 0.0)
    return silog + 0.5 * l1_rel + 0.25 * grad_loss


def normal_cosine_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    g_norm = torch.linalg.norm(gt, dim=1)
    valid = (g_norm > 0.5) & torch.isfinite(gt).all(dim=1)
    if valid.sum() < 16:
        return pred.sum() * 0.0
    gn = gt / torch.clamp(g_norm.unsqueeze(1), min=1e-6)
    cos = (pred * gn).sum(dim=1).clamp(-1.0, 1.0)
    loss_cos = (1.0 - cos[valid]).mean()
    loss_l1 = torch.abs(pred.permute(0, 2, 3, 1)[valid] - gn.permute(0, 2, 3, 1)[valid]).mean()
    return loss_cos + 0.25 * loss_l1


def mask_bce_dice_loss(logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, gt)
    probs = torch.sigmoid(logits)
    inter = (probs * gt).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + gt.sum(dim=(1, 2)) + 1e-6
    dice = 1.0 - (2.0 * inter / denom).mean()
    return 0.5 * bce + 0.5 * dice


class SyntheticSmokeDataset(Dataset):
    """Minimal synthetic smoke-test dataset used ONLY when --synthetic-smoke is explicitly passed."""

    def __init__(self, n: int = 16, img_size: Tuple[int, int] = (224, 384), seed: int = 0):
        self.n = n
        self.h, self.w = img_size

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Dict:
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        cx = self.w * (0.3 + 0.4 * ((idx % 5) / 4.0))
        cy = self.h * 0.5
        mask = (((xx - cx) ** 2 / (self.w * 0.12) ** 2) + ((yy - cy) ** 2 / (self.h * 0.3) ** 2) < 1.0).astype(np.float32)
        depth = np.where(mask > 0.5, 3.0 + 0.2 * np.sin(xx / 20.0), 12.0 + 4.0 * (1.0 - yy / self.h)).astype(np.float32)
        normal = np.zeros((3, self.h, self.w), dtype=np.float32)
        normal[2] = -1.0
        normal[0] = 0.3 * mask
        normal = normal / np.clip(np.linalg.norm(normal, axis=0, keepdims=True), 1e-6, None)
        img = np.stack([0.5 * mask + 0.2, 0.3 * (1 - mask) + 0.1, depth / 20.0], axis=0).astype(np.float32)
        return {
            "id": f"smoke_{idx:03d}",
            "image": torch.from_numpy(img),
            "depth": torch.from_numpy(depth),
            "normal": torch.from_numpy(normal),
            "mask": torch.from_numpy(mask),
            "has_depth": True,
            "has_normal": True,
            "has_mask": True,
            "meta": {"scene_id": "smoke", "lighting": "day", "view_type": "exo", "camera": "cam0"},
        }


def collate_mt(batch: List[Dict]) -> Dict:
    return {
        "id": [b["id"] for b in batch],
        "image": torch.stack([b["image"] for b in batch]),
        "depth": torch.stack([b["depth"] for b in batch]),
        "normal": torch.stack([b["normal"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "has_depth": torch.tensor([bool(b["has_depth"]) for b in batch]),
        "has_normal": torch.tensor([bool(b["has_normal"]) for b in batch]),
        "has_mask": torch.tensor([bool(b["has_mask"]) for b in batch]),
        "meta": [b["meta"] for b in batch],
    }


@torch.inference_mode()
def evaluate_multitask(model: nn.Module, loader: DataLoader, device: torch.device, min_d: float, max_d: float) -> Dict:
    model.eval()
    depth_rows, depth_scaled_rows, normal_rows = [], [], []
    seg_acc = SegMetricAccumulator()
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs)
        pred_d = out["depth"].float().cpu().numpy()
        pred_n = out["normal"].float().permute(0, 2, 3, 1).cpu().numpy()
        pred_m = (torch.sigmoid(out["mask_logit"]).float().cpu().numpy() >= 0.5)

        gt_d = batch["depth"].numpy()
        gt_n = batch["normal"].permute(0, 2, 3, 1).numpy()
        gt_m = batch["mask"].numpy() > 0.5

        for i in range(imgs.shape[0]):
            if batch["has_depth"][i]:
                dm = compute_depth_metrics(pred_d[i], gt_d[i], min_depth=min_d, max_depth=max_d, median_scale=False)
                if dm["valid_pixels"] > 0:
                    depth_rows.append(dm)
                dms = compute_depth_metrics(pred_d[i], gt_d[i], min_depth=min_d, max_depth=max_d, median_scale=True)
                if dms["valid_pixels"] > 0:
                    depth_scaled_rows.append(dms)
            if batch["has_normal"][i]:
                nm = compute_normal_metrics(pred_n[i], gt_n[i])
                if nm["valid_pixels"] > 0:
                    normal_rows.append(nm)
            if batch["has_mask"][i]:
                seg_acc.update(pred_m[i], gt_m[i], meta=batch["meta"][i])

    def avg_dicts(rows: List[Dict]) -> Optional[Dict]:
        if not rows:
            return None
        keys = [k for k in rows[0].keys() if k != "valid_pixels"]
        return {"count": len(rows), **{k: round(float(np.mean([r[k] for r in rows])), 5) for k in keys}}

    return {
        "depth_metric": avg_dicts(depth_rows),
        "depth_median_scaled": avg_dicts(depth_scaled_rows),
        "normal": avg_dicts(normal_rows),
        "human_mask": seg_acc.summary(("scene_id", "lighting", "view_type"))["overall"] if seg_acc.per_image else None,
    }


def partition_gta6_splits(records: List[Dict], train_scene: Optional[str] = None) -> Tuple[List[Dict], Dict[str, List[Dict]]]:
    """Scientifically clean Cross-Scene, Cross-Lighting (Sunset/Night/Overcast), and EGO-POV partition.

    Training pool: Daylight EXO frames from seen scenes (01..08 + bm01, bm02, bm03, bm06), holding out ~12%
    as in_domain_val.
    Strictly held-out test splits:
      - in_domain_val           : held-out Daylight EXO frames from seen scenes
      - cross_scene_day_bm08    : unseen Key Lento scene (bm08 EXO, morning clear daylight)
      - cross_lighting_overcast : unseen street combat scene (bm07 EXO, overcast diffuse)
      - cross_lighting_sunset   : unseen Little Cuba cafe (bm04 EXO, golden hour backlight)
      - cross_lighting_night    : unseen Albany Hotel (bm05 EXO, neon night low-light)
      - cross_view_ego          : ALL 13 EGO-POV frames across bm01..bm08 (zero EGO seen in training!)
    """
    unseen_scene_tags = {
        "bm04_cafe_trio_sunset",
        "bm05_vice_neon_night_trio",
        "bm07_street_combat_overcast",
        "bm08_keylento_diverse_quad",
    }
    if train_scene:
        in_dom_all = [r for r in records if r.get("scene_id") == train_scene and r.get("view_type", "exo") == "exo"]
    else:
        in_dom_all = [
            r for r in records
            if r.get("scene_id") not in unseen_scene_tags
            and r.get("view_type", "exo") == "exo"
            and r.get("lighting", "day") == "day"
        ]
    if not in_dom_all:
        in_dom_all = [r for r in records if r.get("view_type", "exo") == "exo"] or list(records)

    # Deterministic stratified in-domain val (1 frame per seen sequence where N >= 4)
    by_seq: Dict[str, List[Dict]] = {}
    for r in in_dom_all:
        by_seq.setdefault(r["scene_id"], []).append(r)
    train_recs, val_recs = [], []
    for sc, lst in sorted(by_seq.items()):
        lst = sorted(lst, key=lambda x: x["id"])
        if len(lst) >= 4:
            val_recs.append(lst[-1])
            train_recs.extend(lst[:-1])
        else:
            train_recs.extend(lst)
    train_ids = set(r["id"] for r in train_recs)

    eval_splits: Dict[str, List[Dict]] = {}
    if val_recs:
        eval_splits["in_domain_val"] = val_recs
    cs_day = [r for r in records if r["id"] not in train_ids and r.get("scene_id") == "bm08_keylento_diverse_quad" and r.get("view_type") == "exo"]
    if cs_day:
        eval_splits["cross_scene_day_bm08"] = cs_day
    overcast = [r for r in records if r["id"] not in train_ids and r.get("scene_id") == "bm07_street_combat_overcast" and r.get("view_type") == "exo"]
    if overcast:
        eval_splits["cross_lighting_overcast"] = overcast
    sunset = [r for r in records if r["id"] not in train_ids and r.get("scene_id") == "bm04_cafe_trio_sunset" and r.get("view_type") == "exo"]
    if sunset:
        eval_splits["cross_lighting_sunset"] = sunset
    night = [r for r in records if r["id"] not in train_ids and r.get("scene_id") == "bm05_vice_neon_night_trio" and r.get("view_type") == "exo"]
    if night:
        eval_splits["cross_lighting_night"] = night
    ego = [r for r in records if r["id"] not in train_ids and r.get("view_type") == "ego"]
    if ego:
        eval_splits["cross_view_ego"] = ego
    heldout = [r for r in records if r["id"] not in train_ids]
    if heldout:
        eval_splits["all_heldout"] = heldout
    return train_recs, eval_splits


def train_and_eval_mode(
    mode: str,
    train_ds: Dataset,
    eval_loaders: Dict[str, DataLoader],
    device: torch.device,
    args,
) -> Dict:
    seed_everything(args.seed)
    model = MultiTaskGeometryFPN(args.backbone, min_depth=args.min_depth, max_depth=args.max_depth).to(device)

    use_d = mode in ("depth_only", "depth_normal", "multitask_all")
    use_n = mode in ("normal_only", "depth_normal", "multitask_all")
    use_m = mode in ("multitask_all",)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr * 0.3},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": args.lr},
        ],
        weight_decay=1e-4,
    )
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=False, collate_fn=collate_mt,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.steps, 1), eta_min=args.lr * 0.05)

    t0 = time.time()
    step = 0
    losses = []
    model.train()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            gt_d = batch["depth"].to(device, non_blocking=True)
            gt_n = batch["normal"].to(device, non_blocking=True)
            gt_m = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(imgs)
                loss = imgs.sum() * 0.0
                if use_d and batch["has_depth"].any():
                    idx = batch["has_depth"].to(device)
                    loss = loss + silog_grad_depth_loss(out["depth"][idx], gt_d[idx], args.min_depth, args.max_depth)
                if use_n and batch["has_normal"].any():
                    idx = batch["has_normal"].to(device)
                    loss = loss + normal_cosine_loss(out["normal"][idx], gt_n[idx])
                if use_m and batch["has_mask"].any():
                    idx = batch["has_mask"].to(device)
                    loss = loss + 0.75 * mask_bce_dice_loss(out["mask_logit"][idx], gt_m[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            step += 1
            losses.append(float(loss.item()))
            if step % max(1, args.steps // 5) == 0 or step == args.steps:
                print(f"  [{mode}] step {step}/{args.steps} | loss={np.mean(losses[-20:]):.4f} | {time.time()-t0:.1f}s", flush=True)

    eval_out = {}
    for split_name, ev_loader in eval_loaders.items():
        ev = evaluate_multitask(model, ev_loader, device, args.min_depth, args.max_depth)
        eval_out[split_name] = ev
        dm = ev["depth_metric"] or {}
        nm = ev["normal"] or {}
        mm = ev["human_mask"] or {}
        print(
            f"  [EVAL {mode} -> {split_name}] "
            f"AbsRel={dm.get('abs_rel', -1):.4f} d1={dm.get('delta_1', -1):.4f} | "
            f"NormMean={nm.get('mean_deg', -1):.2f}deg | MaskIoU={mm.get('person_iou', -1):.4f}",
            flush=True,
        )

    if args.save_ckpt_dir:
        Path(args.save_ckpt_dir).mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), Path(args.save_ckpt_dir) / f"exp2_{args.backbone}_{mode}.pt")

    return {
        "mode": mode,
        "steps": step,
        "train_seconds": round(time.time() - t0, 2),
        "final_loss": round(float(np.mean(losses[-20:])), 5) if losses else None,
        "eval": eval_out,
    }


def main():
    parser = argparse.ArgumentParser(description="Exp 2: Multi-Task Dense 3D Geometry (Depth + Normals + Mask)")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--gta6-root", type=str, default="./data/leonida4d")
    parser.add_argument("--gta6-manifest", type=str, default=None)
    parser.add_argument("--train-scene", type=str, default=None)
    parser.add_argument("--backbone", choices=("convnext_small", "resnet50"), default="convnext_small")
    parser.add_argument("--modes", type=str, nargs="+", default=["depth_only", "multitask_all"])
    parser.add_argument("--img-h", type=int, default=384)
    parser.add_argument("--img-w", type=int, default=672)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--save-ckpt-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    img_size = (args.img_h, args.img_w)

    if args.synthetic_smoke:
        train_ds = SyntheticSmokeDataset(16, img_size=img_size, seed=1)
        eval_loaders = {
            "synthetic_smoke_val": DataLoader(
                SyntheticSmokeDataset(8, img_size=img_size, seed=2), batch_size=4, shuffle=False, collate_fn=collate_mt
            )
        }
    else:
        records = discover_gta6_records(args.gta6_root, args.gta6_manifest)
        records = [r for r in records if r.get("depth_path") or r.get("normal_path")]
        if not records:
            raise RuntimeError(f"No GTA6 records with depth/normal found under {args.gta6_root}")
        train_recs, eval_splits = partition_gta6_splits(records, args.train_scene)
        train_ds = GTA6MVBenchDataset(train_recs, img_size=img_size, augment=True, max_depth=args.max_depth, seed=args.seed)
        eval_loaders = {
            name: DataLoader(
                GTA6MVBenchDataset(recs, img_size=img_size, augment=False, max_depth=args.max_depth),
                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_mt,
            )
            for name, recs in eval_splits.items()
        }

    report = {
        "experiment": "exp2_multitask_depth_normal_mask",
        "synthetic_smoke": bool(args.synthetic_smoke),
        "backbone": args.backbone,
        "img_size": [args.img_h, args.img_w],
        "steps": args.steps,
        "train_count": len(train_ds),
        "eval_split_counts": {k: len(v.dataset) for k, v in eval_loaders.items()},
        "modes": {},
    }

    for mode in args.modes:
        print(f"\n================ EXP2 MODE: {mode} ================", flush=True)
        report["modes"][mode] = train_and_eval_mode(mode, train_ds, eval_loaders, device, args)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[EXP2 DONE] Saved report to {args.out_json}")


if __name__ == "__main__":
    main()
