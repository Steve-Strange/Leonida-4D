#!/usr/bin/env python3
"""Experiment 1: Controlled 4-Regime Sim2Real Human Segmentation Generalization Benchmark.

Evaluates ALL regimes on the EXACT SAME held-out Real CORE4D Test Set (120 frames, 5 strictly disjoint capture dates)
and optionally on held-out GTA6-MV-Bench Unseen-Scene Test Set:
  (a) zeroshot_coco        : Pretrained DeepLabV3-ResNet50 COCO (class 15 = person), zero fine-tuning
  (b) real_only_{20,50,100}: Fine-tuned ONLY on small CORE4D real train split (low-data scaling curve)
  (c) gta6_only            : Fine-tuned ONLY on GTA6-MV-Bench train split (pure Zero-Shot Sim2Real transfer!)
  (d) mixed_{20,50,100}    : Jointly fine-tuned on CORE4D small real split + GTA6-MV-Bench (balanced domain batches)

Reports global & per-image mIoU, Person IoU, Dice/F1, Precision, Recall, Boundary F1,
plus per-date, per-camera, per-object-category, and per-lighting/view breakdowns.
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision

SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

os.environ.setdefault("TORCH_HOME", str(SUITE_ROOT / ".cache/torch"))

from common.datasets import CORE4DRealSegDataset, GTA6MVBenchDataset, discover_gta6_records
from common.metrics import SegMetricAccumulator

COCO_PERSON_CLASS_ID = 15


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_deeplabv3_binary(warmstart_from_coco: bool = True) -> nn.Module:
    """DeepLabV3-ResNet50 initialized from COCO pretrained weights, adapted to binary person segmentation."""
    model = torchvision.models.segmentation.deeplabv3_resnet50(weights="DEFAULT")

    def adapt_head(head_conv: nn.Conv2d) -> nn.Conv2d:
        new_conv = nn.Conv2d(head_conv.in_channels, 1, kernel_size=1)
        if warmstart_from_coco:
            with torch.no_grad():
                w_bg = head_conv.weight[0]
                b_bg = head_conv.bias[0]
                w_fg = head_conv.weight[COCO_PERSON_CLASS_ID]
                b_fg = head_conv.bias[COCO_PERSON_CLASS_ID]
                new_conv.weight[0].copy_(w_fg - w_bg)
                new_conv.bias[0].copy_(b_fg - b_bg)
        return new_conv

    model.classifier[4] = adapt_head(model.classifier[4])
    if model.aux_classifier is not None:
        model.aux_classifier[4] = adapt_head(model.aux_classifier[4])
    return model


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) + 1e-6
    dice = 1.0 - (2.0 * inter / denom).mean()
    return 0.5 * bce + 0.5 * dice


class MixedDomainDataset(Dataset):
    def __init__(self, real_ds: Dataset, synth_ds: Dataset):
        self.real_ds = real_ds
        self.synth_ds = synth_ds
        self.n_real = len(real_ds)
        self.n_synth = len(synth_ds)

    def __len__(self) -> int:
        return self.n_real + self.n_synth

    def __getitem__(self, idx: int):
        if idx < self.n_real:
            return self.real_ds[idx]
        return self.synth_ds[idx - self.n_real]


def collate_seg(batch: List[Dict]) -> Dict:
    return {
        "id": [b["id"] for b in batch],
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "domain": [b["domain"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }


@torch.inference_mode()
def evaluate_segmentation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    is_coco_multiclass: bool = False,
    thresh: float = 0.5,
    group_keys: Tuple[str, ...] = ("date", "camera", "object_category", "lighting", "view_type", "scene_id"),
) -> Dict:
    model.eval()
    acc = SegMetricAccumulator()
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        gts = batch["mask"].numpy() > 0.5
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs)["out"]
        if is_coco_multiclass:
            preds = (out.argmax(dim=1) == COCO_PERSON_CLASS_ID).cpu().numpy()
        else:
            probs = torch.sigmoid(out[:, 0]).float().cpu().numpy()
            preds = probs >= thresh
        for p, g, m in zip(preds, gts, batch["meta"]):
            acc.update(p, g, meta=m)
    return acc.summary(group_keys=group_keys)


def train_regime(
    regime: str,
    train_ds: Dataset,
    eval_loaders: Dict[str, DataLoader],
    device: torch.device,
    args,
    sampler=None,
) -> Dict:
    seed_everything(args.seed)
    model = build_deeplabv3_binary(warmstart_from_coco=True).to(device)

    backbone_params = list(model.backbone.parameters())
    head_params = list(model.classifier.parameters()) + (
        list(model.aux_classifier.parameters()) if model.aux_classifier is not None else []
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.25},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True if len(train_ds) >= args.batch_size else False,
        collate_fn=collate_seg,
    )

    total_steps = args.steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=args.lr * 0.05)

    t0 = time.time()
    step = 0
    loss_hist = []
    model.train()
    while step < total_steps:
        for batch in loader:
            if step >= total_steps:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            if imgs.shape[0] < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                res = model(imgs)
                loss = bce_dice_loss(res["out"][:, 0], masks)
                if "aux" in res:
                    loss = loss + 0.4 * bce_dice_loss(res["aux"][:, 0], masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            step += 1
            loss_hist.append(float(loss.item()))
            if step % max(1, total_steps // 5) == 0 or step == total_steps:
                print(
                    f"  [{regime}] step {step}/{total_steps} | loss={np.mean(loss_hist[-20:]):.4f} | "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    train_sec = time.time() - t0
    results = {
        "regime": regime,
        "train_samples": len(train_ds),
        "steps": step,
        "train_seconds": round(train_sec, 2),
        "final_loss": round(float(np.mean(loss_hist[-20:])), 5) if loss_hist else None,
        "eval": {},
    }
    for name, ev_loader in eval_loaders.items():
        ev = evaluate_segmentation(model, ev_loader, device, is_coco_multiclass=False)
        results["eval"][name] = ev
        ov = ev["overall"]
        print(
            f"  [EVAL {regime} -> {name}] mIoU={ov['mIoU']:.4f} | PersonIoU={ov['person_iou']:.4f} | "
            f"Dice={ov['dice_f1']:.4f} | BF1={ov['boundary_f1']:.4f}",
            flush=True,
        )

    if args.save_ckpt_dir:
        ckpt_dir = Path(args.save_ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / f"exp1_{regime}.pt")
    return results


def split_gta6_by_scene(records: List[Dict], test_scenes: Optional[List[str]] = None) -> Tuple[List[Dict], List[Dict]]:
    explicit_train = [r for r in records if r.get("split") == "train"]
    explicit_test = [r for r in records if r.get("split") in ("test", "val")]
    if explicit_train and explicit_test:
        return explicit_train, explicit_test
    scenes = sorted(set(r.get("scene_id", "scene_0") for r in records))
    if test_scenes:
        tset = set(test_scenes)
    elif len(scenes) >= 2:
        tset = {scenes[-1]}
    else:
        n_tr = int(0.8 * len(records))
        return records[:n_tr], records[n_tr:]
    tr = [r for r in records if r.get("scene_id") not in tset]
    te = [r for r in records if r.get("scene_id") in tset]
    return tr, te


def main():
    parser = argparse.ArgumentParser(description="Exp 1: Controlled 4-Regime Sim2Real Human Segmentation")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--core4d-meta", type=str, default=str(SUITE_ROOT / "core4d_real_split/metadata.json"))
    parser.add_argument("--gta6-root", type=str, default="./data/leonida4d")
    parser.add_argument("--gta6-manifest", type=str, default=None)
    parser.add_argument("--gta6-test-scenes", type=str, nargs="*", default=None)
    parser.add_argument(
        "--regimes",
        type=str,
        nargs="+",
        default=["zeroshot_coco"],
        help="Any of: zeroshot_coco real_only_20 real_only_50 real_only_100 gta6_only mixed_20 mixed_50 mixed_100 all",
    )
    parser.add_argument("--img-h", type=int, default=448)
    parser.add_argument("--img-w", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--real-ratio", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--save-ckpt-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    img_size = (args.img_h, args.img_w)

    regimes = args.regimes
    if "all" in regimes:
        regimes = ["zeroshot_coco", "real_only_20", "real_only_50", "real_only_100", "gta6_only", "mixed_20", "mixed_50", "mixed_100"]

    core4d_test_ds = CORE4DRealSegDataset(args.core4d_meta, split="test", img_size=img_size, augment=False)
    eval_loaders: Dict[str, DataLoader] = {
        "core4d_real_test": DataLoader(
            core4d_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_seg
        )
    }

    gta6_train_recs, gta6_test_recs = [], []
    needs_gta6 = any(("gta6" in r or "mixed" in r) for r in regimes)
    gta6_all = discover_gta6_records(args.gta6_root, args.gta6_manifest)
    gta6_with_mask = [r for r in gta6_all if r.get("human_mask_path") and os.path.isfile(r["human_mask_path"])]
    if gta6_with_mask:
        gta6_train_recs, gta6_test_recs = split_gta6_by_scene(gta6_with_mask, args.gta6_test_scenes)
        if gta6_test_recs:
            gta6_test_ds = GTA6MVBenchDataset(gta6_test_recs, img_size=img_size, require_mask=True, augment=False)
            eval_loaders["gta6_unseen_test"] = DataLoader(
                gta6_test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_seg
            )
    elif needs_gta6:
        raise RuntimeError(f"GTA6 regimes requested ({regimes}), but no labeled GTA6 frames found under {args.gta6_root}")

    report = {
        "experiment": "exp1_sim2real_human_segmentation",
        "backbone": "deeplabv3_resnet50_coco",
        "img_size": [args.img_h, args.img_w],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "core4d_test_count": len(core4d_test_ds),
        "gta6_train_count": len(gta6_train_recs),
        "gta6_test_count": len(gta6_test_recs),
        "regimes": {},
    }

    for regime in regimes:
        print(f"\n================ REGIME: {regime} ================", flush=True)
        if regime == "zeroshot_coco":
            t0 = time.time()
            model = torchvision.models.segmentation.deeplabv3_resnet50(weights="DEFAULT").to(device).eval()
            ev_map = {}
            for name, ev_loader in eval_loaders.items():
                ev = evaluate_segmentation(model, ev_loader, device, is_coco_multiclass=True)
                ev_map[name] = ev
                ov = ev["overall"]
                print(
                    f"  [EVAL zeroshot_coco -> {name}] mIoU={ov['mIoU']:.4f} | PersonIoU={ov['person_iou']:.4f} | "
                    f"Dice={ov['dice_f1']:.4f} | BF1={ov['boundary_f1']:.4f}",
                    flush=True,
                )
            report["regimes"][regime] = {
                "regime": regime,
                "train_samples": 0,
                "steps": 0,
                "eval_seconds": round(time.time() - t0, 2),
                "eval": ev_map,
            }
        elif regime.startswith("real_only_"):
            sub = "subset_" + regime.split("_")[-1]
            tr_ds = CORE4DRealSegDataset(args.core4d_meta, split="train", subset=sub, img_size=img_size, augment=True, seed=args.seed)
            report["regimes"][regime] = train_regime(regime, tr_ds, eval_loaders, device, args)
        elif regime == "gta6_only":
            tr_ds = GTA6MVBenchDataset(gta6_train_recs, img_size=img_size, require_mask=True, augment=True, seed=args.seed)
            report["regimes"][regime] = train_regime(regime, tr_ds, eval_loaders, device, args)
        elif regime.startswith("mixed_"):
            sub = "subset_" + regime.split("_")[-1]
            real_ds = CORE4DRealSegDataset(args.core4d_meta, split="train", subset=sub, img_size=img_size, augment=True, seed=args.seed)
            synth_ds = GTA6MVBenchDataset(gta6_train_recs, img_size=img_size, require_mask=True, augment=True, seed=args.seed + 1)
            mix_ds = MixedDomainDataset(real_ds, synth_ds)
            w_real = args.real_ratio / max(len(real_ds), 1)
            w_synth = (1.0 - args.real_ratio) / max(len(synth_ds), 1)
            weights = [w_real] * len(real_ds) + [w_synth] * len(synth_ds)
            gen = torch.Generator().manual_seed(args.seed)
            sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size, replacement=True, generator=gen)
            report["regimes"][regime] = train_regime(regime, mix_ds, eval_loaders, device, args, sampler=sampler)
        else:
            raise ValueError(f"Unknown regime: {regime}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[EXP1 DONE] Saved full report to {args.out_json}")


if __name__ == "__main__":
    main()
