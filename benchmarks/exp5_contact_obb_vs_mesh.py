#!/usr/bin/env python3
"""Experiment 5: Controlled 2x2 Causal Ablation (OBB vs Watertight Mesh x Raw IK vs Stage-C Physics).

Evaluates whether fine-grained watertight mesh SDF supervision and Stage-C penetration-free
physics refinement causally improve downstream multi-view 3D Hand-Object Contact & 2D Contact-Region
prediction under STRICTLY UNSEEN lighting (Golden Hour Sunset & Neon Night HDRIs) and STRICTLY
UNSEEN counterfactual object geometries (cylindrical Soda Can & chunky 3.4cm Compact Tool Box).

Controlled 2x2 Factorial Matrix (matched ConvNeXt-Small-FPN backbone, seed, epochs, budget):
  - Group A (OBB + Raw IK):       Raw IK renders + Coarse OBB / 0.24m sphere pseudo-contact labels
  - Group B (Mesh + Raw IK):      Raw IK renders + Tight Watertight Mesh SDF labels (no Stage-C)
  - Group C (OBB + Stage-C):      Stage-C renders + Coarse OBB unsigned proximity labels
  - Group D (Ours, Mesh+Stage-C): Stage-C renders + Exact-SDF Zero-Penetration Contact Maps (+ Counterfactual CAD)
  - Control D_single (Optional):  Identical to Group D but trained ONLY on single Slim Smartphone
                                  (isolates the exact Counterfactual CAD Augmentation gain!)

Independent Ground-Truth Evaluation on Held-Out Unseen Objects x Unseen Lighting:
  1. 3D Contact AUPRC (over all N x 778 right-hand MANO vertices)
  2. 3D Contact F1 (at threshold 0.5 and best F1)
  3. 2D Contact IoU (pixel-wise foreground contact region IoU)
  4. Fingertip-to-Object Distance MAE (mm, averaged across all 5 fingers vs exact libigl SDF)
  5. False-Contact Rate under Penetration (FCR-Pen %, fraction of truly penetrating vertices
     SDF < -1.0 mm in held-out Raw-IK penetration stress probes falsely predicted as contact >= 0.5)

Usage (parallel across GPUs 4, 5, 6, 7):
  CUDA_VISIBLE_DEVICES=4 python exp5_contact_obb_vs_mesh.py --stage train --group A --dataset-dir ... --out-dir ...
  CUDA_VISIBLE_DEVICES=5 python exp5_contact_obb_vs_mesh.py --stage train --group B --dataset-dir ... --out-dir ...
  CUDA_VISIBLE_DEVICES=6 python exp5_contact_obb_vs_mesh.py --stage train --group C --dataset-dir ... --out-dir ...
  CUDA_VISIBLE_DEVICES=7 python exp5_contact_obb_vs_mesh.py --stage train --group D --dataset-dir ... --out-dir ...
  python exp5_contact_obb_vs_mesh.py --stage summarize --dataset-dir ... --out-dir ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms.functional as TF


GROUP_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "Group A: Coarse OBB + Raw IK",
        "short": "A: OBB + Raw IK",
        "geometry": "Coarse OBB",
        "physics": "Raw IK",
        "pose_tag": "raw_ik",
        "c3d_key": "c3d_obb_raw",
        "m2d_key": "m2d_obb_raw",
        "tip_key": "tip_obb_mm",
        "train_objects": ["slim_smartphone", "thick_actioncam", "wide_tablet"],
    },
    "B": {
        "name": "Group B: Watertight Mesh + Raw IK",
        "short": "B: Mesh + Raw IK",
        "geometry": "Watertight Mesh",
        "physics": "Raw IK",
        "pose_tag": "raw_ik",
        "c3d_key": "c3d_mesh_naive",
        "m2d_key": "m2d_naive",
        "tip_key": "tip_exact_mm",
        "train_objects": ["slim_smartphone", "thick_actioncam", "wide_tablet"],
    },
    "C": {
        "name": "Group C: Coarse OBB + Stage-C Physics",
        "short": "C: OBB + Stage-C",
        "geometry": "Coarse OBB",
        "physics": "Stage-C SDF",
        "pose_tag": "stage_c",
        "c3d_key": "c3d_obb",
        "m2d_key": "m2d_obb",
        "tip_key": "tip_obb_mm",
        "train_objects": ["slim_smartphone", "thick_actioncam", "wide_tablet"],
    },
    "D": {
        "name": "Group D (Ours): Watertight Mesh + Stage-C Exact-SDF",
        "short": "D (Ours): Mesh + Stage-C",
        "geometry": "Watertight Mesh",
        "physics": "Stage-C SDF",
        "pose_tag": "stage_c",
        "c3d_key": "c3d_exact_clean",
        "m2d_key": "m2d_exact",
        "tip_key": "tip_exact_mm",
        "train_objects": ["slim_smartphone", "thick_actioncam", "wide_tablet"],
    },
    "D_single": {
        "name": "Control D-Single: Mesh + Stage-C (Single Phone, No CF-CAD)",
        "short": "D-Single (No CF-CAD)",
        "geometry": "Watertight Mesh",
        "physics": "Stage-C SDF (1 Obj)",
        "pose_tag": "stage_c",
        "c3d_key": "c3d_exact_clean",
        "m2d_key": "m2d_exact",
        "tip_key": "tip_exact_mm",
        "train_objects": ["slim_smartphone"],
    },
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Multi-View HOI Contact Dataset
# =============================================================================

def load_manifest_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    mp = dataset_dir / "manifest_all.jsonl"
    if mp.is_file():
        return [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = []
    for sub in sorted(dataset_dir.iterdir()):
        p = sub / "manifest.jsonl"
        if p.is_file():
            rows.extend([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
    return rows


class HOIContactDataset(Dataset):
    """Multi-view RGB -> (3D 778-vert MANO contact, 2D contact region mask, 5-fingertip distance mm)."""

    def __init__(
        self,
        dataset_dir: Path,
        rows: list[dict[str, Any]],
        c3d_key: str,
        m2d_key: str,
        tip_key: str,
        img_size: int = 256,
        augment: bool = False,
    ):
        self.dataset_dir = dataset_dir
        self.rows = rows
        self.c3d_key = c3d_key
        self.m2d_key = m2d_key
        self.tip_key = tip_key
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        im = Image.open(self.dataset_dir / row["image_rel"]).convert("RGB")
        if im.size != (self.img_size, self.img_size):
            im = im.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        lbl = np.load(self.dataset_dir / row["label_rel"], allow_pickle=False)

        c3d = lbl[self.c3d_key].astype(np.float32)
        m2d = lbl[self.m2d_key].astype(np.float32)
        tip_mm = np.clip(lbl[self.tip_key].astype(np.float32), 0.0, 120.0)
        pen_mask = lbl["pen_mask_3d"].astype(np.float32)
        fg_mask = lbl["fg_mask"].astype(np.float32)

        # Exact independent GT always returned for clean evaluation
        c3d_gt = lbl["c3d_exact_clean"].astype(np.float32)
        m2d_gt = lbl["m2d_exact"].astype(np.float32)
        tip_gt_mm = np.clip(lbl["tip_exact_mm"].astype(np.float32), 0.0, 120.0)

        img_t = TF.to_tensor(im)  # (3, H, W) in [0, 1]
        m2d_t = torch.from_numpy(m2d).unsqueeze(0)
        m2d_gt_t = torch.from_numpy(m2d_gt).unsqueeze(0)
        fg_t = torch.from_numpy(fg_mask).unsqueeze(0)

        if self.augment:
            # Photometric domain randomization (identical across all 4 groups to support cross-HDRI transfer!)
            b_fac = random.uniform(0.65, 1.35)
            c_fac = random.uniform(0.75, 1.30)
            s_fac = random.uniform(0.70, 1.40)
            h_fac = random.uniform(-0.08, 0.08)
            img_t = TF.adjust_brightness(img_t, b_fac)
            img_t = TF.adjust_contrast(img_t, c_fac)
            img_t = TF.adjust_saturation(img_t, s_fac)
            img_t = TF.adjust_hue(img_t, h_fac)
            # Mild random color tint simulating warm sunset / cool neon shift
            tint = torch.tensor([random.uniform(0.88, 1.12), random.uniform(0.88, 1.12), random.uniform(0.88, 1.12)]).view(3, 1, 1)
            img_t = torch.clamp(img_t * tint, 0.0, 1.0)
            # Mild spatial translation/scale jitter applied identically to image & 2D mask
            if random.random() < 0.7:
                scale = random.uniform(0.90, 1.10)
                tx = int(round(random.uniform(-0.06, 0.06) * self.img_size))
                ty = int(round(random.uniform(-0.06, 0.06) * self.img_size))
                ang = random.uniform(-10.0, 10.0)
                img_t = TF.affine(img_t, angle=ang, translate=[tx, ty], scale=scale, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.BILINEAR)
                m2d_t = TF.affine(m2d_t, angle=ang, translate=[tx, ty], scale=scale, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.NEAREST)
                fg_t = TF.affine(fg_t, angle=ang, translate=[tx, ty], scale=scale, shear=[0.0, 0.0], interpolation=TF.InterpolationMode.NEAREST)

        img_t = TF.normalize(img_t, IMAGENET_MEAN, IMAGENET_STD)
        return dict(
            id=row["id"],
            object=row["object"],
            lighting=row["lighting"],
            pose_tag=row["pose_tag"],
            image=img_t,
            c3d_sup=torch.from_numpy(c3d),
            m2d_sup=m2d_t.squeeze(0),
            tip_sup_mm=torch.from_numpy(tip_mm),
            c3d_gt=torch.from_numpy(c3d_gt),
            m2d_gt=m2d_gt_t.squeeze(0),
            tip_gt_mm=torch.from_numpy(tip_gt_mm),
            pen_mask_3d=torch.from_numpy(pen_mask),
            fg_mask=fg_t.squeeze(0),
        )


# =============================================================================
# 2. Matched ConvNeXt-Small-FPN Multi-Task 3D/2D Contact Model
# =============================================================================

class ContactFPNNet(nn.Module):
    """Matched ConvNeXt-Small-FPN predicting 2D Contact Region + 3D 778-vert Contact + 5-Fingertip Gap (mm)."""

    def __init__(self, backbone: str = "convnext_small", fpn_dim: int = 192, n_mano_verts: int = 778):
        super().__init__()
        if backbone == "convnext_small":
            net = torchvision.models.convnext_small(weights="DEFAULT")
            f = net.features
            self.stage1 = nn.Sequential(f[0], f[1])  # stride 4, 96
            self.stage2 = nn.Sequential(f[2], f[3])  # stride 8, 192
            self.stage3 = nn.Sequential(f[4], f[5])  # stride 16, 384
            self.stage4 = nn.Sequential(f[6], f[7])  # stride 32, 768
            chs = [96, 192, 384, 768]
        elif backbone == "resnet50":
            net = torchvision.models.resnet50(weights="DEFAULT")
            self.stage1 = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            self.stage2 = net.layer2
            self.stage3 = net.layer3
            self.stage4 = net.layer4
            chs = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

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
        # Head 1: Dense 2D Contact-Region Map (H, W)
        self.head_2d = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(fpn_dim // 2, 1, 1),
        )
        # Spatial contact-attention pooling feeding 3D contact & fingertip distance heads
        self.attn_pool = nn.Conv2d(fpn_dim, 1, 1)
        feat_dim = fpn_dim * 2 + chs[-1]
        # Head 2: 3D MANO 778-Vertex Contact Logits
        self.head_3d = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, n_mano_verts),
        )
        # Head 3: 5-Fingertip Distance Regression (mm, non-negative via softplus)
        self.head_tip = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 5),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        ps = [lat(f) for lat, f in zip(self.laterals, [c1, c2, c3, c4])]
        for i in range(len(ps) - 2, -1, -1):
            ps[i] = ps[i] + F.interpolate(ps[i + 1], size=ps[i].shape[-2:], mode="bilinear", align_corners=False)
        ps = [sm(p) for sm, p in zip(self.smooths, ps)]
        sz = ps[0].shape[-2:]
        up = [ps[0]] + [F.interpolate(p, size=sz, mode="bilinear", align_corners=False) for p in ps[1:]]
        shared = self.fuse(torch.cat(up, dim=1))

        logit_2d = F.interpolate(self.head_2d(shared), size=(H, W), mode="bilinear", align_corners=False)[:, 0]

        # Global mean + learned contact-attention pooled embedding + deep c4 embedding
        w_att = torch.softmax(self.attn_pool(shared).flatten(2), dim=-1)  # (B, 1, HW)
        f_att = torch.bmm(w_att, shared.flatten(2).transpose(1, 2)).squeeze(1)  # (B, fpn_dim)
        f_avg = shared.mean(dim=(2, 3))
        f_c4 = c4.mean(dim=(2, 3))
        emb = torch.cat([f_att, f_avg, f_c4], dim=1)

        logit_3d = self.head_3d(emb)
        tip_mm = F.softplus(self.head_tip(emb))
        return dict(logit_2d=logit_2d, logit_3d=logit_3d, tip_mm=tip_mm)


# =============================================================================
# 3. Exact Metrics (Zero External Dependencies: AUPRC, F1, 2D IoU, MAE, FCR-Pen)
# =============================================================================

def compute_exact_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact area under the precision-recall curve (average precision)."""
    y_t = (y_true.ravel() > 0.5).astype(np.int64)
    y_s = y_score.ravel().astype(np.float64)
    n_pos = int(y_t.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_s, kind="mergesort")
    y_t = y_t[order]
    tp = np.cumsum(y_t)
    fp = np.cumsum(1 - y_t)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / float(n_pos)
    # Standard step-wise average precision: sum(delta_rec * prec)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def compute_f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float = 0.5) -> tuple[float, float, float]:
    yt = y_true.ravel() > 0.5
    yp = y_score.ravel() >= thr
    tp = float(np.logical_and(yt, yp).sum())
    fp = float(np.logical_and(~yt, yp).sum())
    fn = float(np.logical_and(yt, ~yp).sum())
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return f1, prec, rec


def compute_best_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best = 0.0
    for thr in np.linspace(0.10, 0.90, 17):
        f1, _, _ = compute_f1_at_threshold(y_true, y_score, float(thr))
        best = max(best, f1)
    return best


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(-1, -2) if logits.ndim == 3 else -1)
    denom = probs.sum(dim=(-1, -2) if logits.ndim == 3 else -1) + target.sum(dim=(-1, -2) if logits.ndim == 3 else -1) + 1e-6
    dice = 1.0 - (2.0 * inter / denom).mean()
    return 0.55 * bce + 0.45 * dice


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    penprobe_loader: DataLoader,
    device: torch.device,
    save_vis_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained contact model on held-out unseen objects x unseen lighting + penetration probe."""
    model.eval()
    all_c3d_gt, all_c3d_prob = [], []
    all_tip_gt, all_tip_pred = [], []
    iou_inter_sum, iou_union_sum = 0.0, 0.0
    per_slice: dict[str, dict[str, list]] = {}
    saved_vis = 0

    for batch in test_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        p3d = torch.sigmoid(out["logit_3d"]).cpu().numpy()
        p2d = torch.sigmoid(out["logit_2d"]).cpu().numpy()
        tip_p = out["tip_mm"].cpu().numpy()

        c3d_gt = batch["c3d_gt"].numpy()
        m2d_gt = batch["m2d_gt"].numpy()
        tip_gt = batch["tip_gt_mm"].numpy()

        all_c3d_gt.append(c3d_gt)
        all_c3d_prob.append(p3d)
        all_tip_gt.append(tip_gt)
        all_tip_pred.append(tip_p)

        pred_m = p2d >= 0.5
        gt_m = m2d_gt >= 0.5
        iou_inter_sum += float(np.logical_and(pred_m, gt_m).sum())
        iou_union_sum += float(np.logical_or(pred_m, gt_m).sum())

        for bi in range(len(batch["id"])):
            for skey in (f"lighting:{batch['lighting'][bi]}", f"object:{batch['object'][bi]}"):
                d = per_slice.setdefault(skey, dict(gt3=[], pr3=[], tip_err=[], inter=0.0, union=0.0))
                d["gt3"].append(c3d_gt[bi])
                d["pr3"].append(p3d[bi])
                d["tip_err"].append(np.abs(tip_p[bi] - tip_gt[bi]))
                d["inter"] += float(np.logical_and(pred_m[bi], gt_m[bi]).sum())
                d["union"] += float(np.logical_or(pred_m[bi], gt_m[bi]).sum())

            if save_vis_dir is not None and saved_vis < 8:
                # Save qualitative predictions for canonical hero frames (f10 v0/v2)
                sid = batch["id"][bi]
                if ("_f10_v0_" in sid) or ("_f10_v2_" in sid):
                    save_vis_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        save_vis_dir / f"{sid}.npz",
                        p2d=p2d[bi].astype(np.float32),
                        m2d_gt=m2d_gt[bi].astype(np.float32),
                        p3d=p3d[bi].astype(np.float32),
                        c3d_gt=c3d_gt[bi].astype(np.float32),
                        tip_pred_mm=tip_p[bi].astype(np.float32),
                        tip_gt_mm=tip_gt[bi].astype(np.float32),
                    )
                    saved_vis += 1

    gt3_all = np.concatenate(all_c3d_gt, axis=0)
    pr3_all = np.concatenate(all_c3d_prob, axis=0)
    tip_gt_all = np.concatenate(all_tip_gt, axis=0)
    tip_pr_all = np.concatenate(all_tip_pred, axis=0)

    auprc = compute_exact_auprc(gt3_all, pr3_all)
    f1_05, prec_05, rec_05 = compute_f1_at_threshold(gt3_all, pr3_all, 0.5)
    f1_best = compute_best_f1(gt3_all, pr3_all)
    iou_2d = iou_inter_sum / max(iou_union_sum, 1.0)
    tip_mae = float(np.abs(tip_pr_all - tip_gt_all).mean())
    tip_per_finger = [round(float(x), 2) for x in np.abs(tip_pr_all - tip_gt_all).mean(axis=0)]

    # Penetration Stress-Test Probe: False-Contact Rate on truly penetrating vertices (SDF < -1.0 mm)!
    pen_total = 0
    pen_false_pos = 0
    pen_mean_prob_sum = 0.0
    pen_by_obj: dict[str, list[float]] = {}
    for batch in penprobe_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        p3d = torch.sigmoid(out["logit_3d"]).cpu().numpy()
        pmask = batch["pen_mask_3d"].numpy() > 0.5
        for bi in range(len(batch["id"])):
            m = pmask[bi]
            if m.any():
                probs_pen = p3d[bi][m]
                pen_total += int(m.sum())
                pen_false_pos += int((probs_pen >= 0.5).sum())
                pen_mean_prob_sum += float(probs_pen.sum())
                pen_by_obj.setdefault(batch["object"][bi], []).extend((probs_pen >= 0.5).astype(np.float32).tolist())

    fcr_pen_pct = 100.0 * pen_false_pos / max(pen_total, 1)
    fcr_pen_mean_prob = pen_mean_prob_sum / max(pen_total, 1)

    slice_summary = {}
    for skey, d in per_slice.items():
        g3 = np.asarray(d["gt3"])
        p3 = np.asarray(d["pr3"])
        sf1, _, _ = compute_f1_at_threshold(g3, p3, 0.5)
        slice_summary[skey] = dict(
            count=len(d["gt3"]),
            auprc_3d=round(compute_exact_auprc(g3, p3), 4),
            f1_3d=round(sf1, 4),
            iou_2d=round(d["inter"] / max(d["union"], 1.0), 4),
            tip_mae_mm=round(float(np.mean(d["tip_err"])), 2),
        )

    return dict(
        n_test_views=int(len(gt3_all)),
        n_pen_probe_verts=int(pen_total),
        auprc_3d=round(auprc, 4),
        f1_3d=round(f1_05, 4),
        f1_3d_best=round(f1_best, 4),
        prec_3d=round(prec_05, 4),
        rec_3d=round(rec_05, 4),
        iou_2d=round(iou_2d, 4),
        tip_mae_mm=round(tip_mae, 2),
        tip_mae_per_finger_mm=tip_per_finger,
        fcr_pen_pct=round(fcr_pen_pct, 2),
        fcr_pen_mean_prob=round(fcr_pen_mean_prob, 4),
        fcr_pen_by_object={k: round(100.0 * float(np.mean(v)), 2) for k, v in pen_by_obj.items()},
        slices=slice_summary,
    )


# =============================================================================
# 4. Training & Summarization Entrypoints
# =============================================================================

def stage_train(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    seed_everything(args.seed)
    spec = GROUP_SPECS[args.group]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rows = load_manifest_rows(args.dataset_dir)
    train_rows = [
        r for r in rows
        if r["subset"] == f"train_{spec['pose_tag']}" and r["object"] in spec["train_objects"]
    ]
    test_rows = [
        r for r in rows
        if r["split"] == "test_unseen" and r["subset"].startswith("test_") and r["pose_tag"] == "stage_c"
    ]
    penprobe_rows = [
        r for r in rows
        if r["split"] == "test_unseen" and r["subset"].startswith("penprobe_") and r["pose_tag"] == "raw_ik"
    ]

    print(
        f"[Exp5 Group {args.group}] {spec['name']} | device={device} | "
        f"train={len(train_rows)} (objs={spec['train_objects']}) | test_unseen={len(test_rows)} | pen_probe={len(penprobe_rows)}",
        flush=True,
    )

    train_ds = HOIContactDataset(
        args.dataset_dir, train_rows,
        c3d_key=spec["c3d_key"], m2d_key=spec["m2d_key"], tip_key=spec["tip_key"],
        img_size=args.img_size, augment=True,
    )
    test_ds = HOIContactDataset(
        args.dataset_dir, test_rows,
        c3d_key="c3d_exact_clean", m2d_key="m2d_exact", tip_key="tip_exact_mm",
        img_size=args.img_size, augment=False,
    )
    pen_ds = HOIContactDataset(
        args.dataset_dir, penprobe_rows,
        c3d_key="c3d_exact_clean", m2d_key="m2d_exact", tip_key="tip_exact_mm",
        img_size=args.img_size, augment=False,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    pen_loader = DataLoader(pen_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = ContactFPNNet(backbone=args.backbone, fpn_dim=192, n_mano_verts=778).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Match total gradient updates cleanly if D_single has 1/3 data? Keep matched epoch budget (or scale steps equally!)
    # Prompt explicitly specifies: "same architecture, epochs, seed, budget" -> identical epochs!
    total_steps = args.epochs * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    loss_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            c3d_sup = batch["c3d_sup"].to(device, non_blocking=True)
            m2d_sup = batch["m2d_sup"].to(device, non_blocking=True)
            tip_sup = batch["tip_sup_mm"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(imgs)
                l_3d = bce_dice_loss(out["logit_3d"], c3d_sup)
                l_2d = bce_dice_loss(out["logit_2d"], m2d_sup)
                l_tip = F.smooth_l1_loss(out["tip_mm"], tip_sup, beta=2.0) / 10.0
                loss = 1.2 * l_3d + 1.0 * l_2d + 0.6 * l_tip

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_loss += float(loss.item())
            n_b += 1

        avg_l = ep_loss / max(n_b, 1)
        loss_history.append(round(avg_l, 4))
        if epoch in (1, 10, 25, args.epochs):
            print(f"[Group {args.group}] Epoch {epoch:02d}/{args.epochs} | loss={avg_l:.4f}", flush=True)

    train_s = round(time.perf_counter() - t0, 2)
    grp_dir = args.out_dir / f"group_{args.group}"
    grp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), grp_dir / "model_final.pt")

    eval_res = evaluate_model(model, test_loader, pen_loader, device, save_vis_dir=grp_dir / "qual_preds")
    report = dict(
        group=args.group,
        spec=spec,
        backbone=args.backbone,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_count=len(train_rows),
        train_seconds=train_s,
        final_loss=loss_history[-1],
        loss_history=loss_history,
        eval_unseen_ood=eval_res,
    )
    (grp_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[Group {args.group}] EVAL UNSEEN OOD ({eval_res['n_test_views']} views): "
        f"3D AUPRC={eval_res['auprc_3d']:.4f} | 3D F1={eval_res['f1_3d']:.4f} | "
        f"2D IoU={eval_res['iou_2d']:.4f} | Tip MAE={eval_res['tip_mae_mm']:.2f}mm | "
        f"FCR-Pen={eval_res['fcr_pen_pct']:.2f}% (in {train_s}s)",
        flush=True,
    )


def stage_summarize(args: argparse.Namespace) -> None:
    """Merge all trained Exp 5 group metrics & compute exact 2x2 factorial causal effects."""
    groups_found = {}
    for g in ("A", "B", "C", "D", "D_single"):
        p = args.out_dir / f"group_{g}" / "metrics.json"
        if p.is_file():
            groups_found[g] = json.loads(p.read_text(encoding="utf-8"))

    # Compute exact 2x2 ANOVA / causal main effects if A, B, C, D exist
    causal_effects = {}
    if all(g in groups_found for g in ("A", "B", "C", "D")):
        for mkey in ("auprc_3d", "f1_3d", "iou_2d", "tip_mae_mm", "fcr_pen_pct"):
            vA = groups_found["A"]["eval_unseen_ood"][mkey]
            vB = groups_found["B"]["eval_unseen_ood"][mkey]
            vC = groups_found["C"]["eval_unseen_ood"][mkey]
            vD = groups_found["D"]["eval_unseen_ood"][mkey]
            main_mesh = 0.5 * ((vB - vA) + (vD - vC))
            main_phys = 0.5 * ((vC - vA) + (vD - vB))
            synergy = (vD - vC) - (vB - vA)
            causal_effects[mkey] = dict(
                A=vA, B=vB, C=vC, D=vD,
                delta_D_minus_A=round(vD - vA, 4),
                main_effect_watertight_mesh=round(main_mesh, 4),
                main_effect_stage_c_physics=round(main_phys, 4),
                interaction_synergy=round(synergy, 4),
            )
            if "D_single" in groups_found:
                vDs = groups_found["D_single"]["eval_unseen_ood"][mkey]
                causal_effects[mkey]["D_single"] = vDs
                causal_effects[mkey]["delta_counterfactual_cad_aug"] = round(vD - vDs, 4)

    merged = dict(
        schema="leonida4d_exp5_obb_vs_mesh_causal_ablation_v1",
        groups=groups_found,
        causal_2x2_effects=causal_effects,
    )
    out_p = args.out_dir / "exp5_metrics.json"
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[SUMMARIZE] Saved merged Exp 5 causal ablation results -> {out_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "summarize"), required=True)
    parser.add_argument("--group", choices=list(GROUP_SPECS.keys()), default="D")
    parser.add_argument("--dataset-dir", type=Path, default=Path("./out/exp5_contact_ablation/dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("./out/exp5_contact_ablation"))
    parser.add_argument("--torch-home", type=Path, default=None)
    parser.add_argument("--backbone", choices=("convnext_small", "resnet50"), default="convnext_small")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.torch_home is not None:
        os.environ["TORCH_HOME"] = str(args.torch_home)

    if args.stage == "train":
        stage_train(args)
    elif args.stage == "summarize":
        stage_summarize(args)


if __name__ == "__main__":
    main()
