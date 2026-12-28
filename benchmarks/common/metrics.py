#!/usr/bin/env python3
"""Standardized evaluation metrics for Segmentation, Depth, Surface Normals, and 3D Multi-View Geometry."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def _mask_to_boundary(mask_bin: np.ndarray, dilation_ratio: float = 0.008) -> Tuple[np.ndarray, int]:
    """Extract 1-px morphological boundary and tolerance radius proportional to image diagonal."""
    h, w = mask_bin.shape
    diag = np.sqrt(float(h * h + w * w))
    tol = max(1, int(round(dilation_ratio * diag)))
    u8 = (mask_bin > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    eroded = cv2.erode(u8, kernel, iterations=1)
    boundary = (u8 - eroded) > 0
    return boundary, tol


def compute_boundary_f1(pred_bin: np.ndarray, gt_bin: np.ndarray, dilation_ratio: float = 0.008) -> float:
    """DAVIS / Berkeley Boundary F1 score between binary prediction and GT masks."""
    pb, tol = _mask_to_boundary(pred_bin, dilation_ratio)
    gb, _ = _mask_to_boundary(gt_bin, dilation_ratio)
    p_cnt = int(pb.sum())
    g_cnt = int(gb.sum())
    if p_cnt == 0 and g_cnt == 0:
        return 1.0
    if p_cnt == 0 or g_cnt == 0:
        return 0.0
    ksize = 2 * tol + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    pb_dil = cv2.dilate(pb.astype(np.uint8), disk) > 0
    gb_dil = cv2.dilate(gb.astype(np.uint8), disk) > 0
    prec = float((pb & gb_dil).sum()) / float(p_cnt)
    rec = float((gb & pb_dil).sum()) / float(g_cnt)
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def compute_seg_sample_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, dilation_ratio: float = 0.008) -> Dict[str, float]:
    """Compute per-image binary segmentation counts and metrics."""
    p = pred_bin.astype(bool)
    g = gt_bin.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g).sum())
    person_iou = tp / max(tp + fp + fn, 1)
    bg_iou = tn / max(tn + fp + fn, 1)
    miou = 0.5 * (person_iou + bg_iou)
    dice = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    bf1 = compute_boundary_f1(p, g, dilation_ratio=dilation_ratio)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "person_iou": float(person_iou),
        "bg_iou": float(bg_iou),
        "mIoU": float(miou),
        "dice_f1": float(dice),
        "precision": float(prec),
        "recall": float(rec),
        "boundary_f1": float(bf1),
    }


class SegMetricAccumulator:
    """Accumulates both global pixel-level (micro) and per-image (macro) segmentation metrics + breakdowns."""

    def __init__(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self.per_image: List[Dict] = []

    def update(self, pred_bin: np.ndarray, gt_bin: np.ndarray, meta: Optional[Dict] = None) -> Dict[str, float]:
        m = compute_seg_sample_metrics(pred_bin, gt_bin)
        self.tp += m["tp"]
        self.fp += m["fp"]
        self.fn += m["fn"]
        self.tn += m["tn"]
        row = dict(m)
        if meta:
            row["meta"] = meta
        self.per_image.append(row)
        return m

    @staticmethod
    def _summarize_rows(rows: List[Dict]) -> Dict[str, float]:
        if not rows:
            return {"count": 0}
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        tn = sum(r["tn"] for r in rows)
        p_iou = tp / max(tp + fp + fn, 1)
        b_iou = tn / max(tn + fp + fn, 1)
        miou = 0.5 * (p_iou + b_iou)
        dice = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {
            "count": len(rows),
            "mIoU": round(float(miou), 5),
            "person_iou": round(float(p_iou), 5),
            "bg_iou": round(float(b_iou), 5),
            "dice_f1": round(float(dice), 5),
            "precision": round(float(prec), 5),
            "recall": round(float(rec), 5),
            "boundary_f1": round(float(np.mean([r["boundary_f1"] for r in rows])), 5),
            "mean_image_person_iou": round(float(np.mean([r["person_iou"] for r in rows])), 5),
            "mean_image_mIoU": round(float(np.mean([r["mIoU"] for r in rows])), 5),
            "mean_image_dice": round(float(np.mean([r["dice_f1"] for r in rows])), 5),
        }

    def summary(self, group_keys: Tuple[str, ...] = ()) -> Dict:
        out = {"overall": self._summarize_rows(self.per_image)}
        for key in group_keys:
            groups: Dict[str, List[Dict]] = {}
            for r in self.per_image:
                val = r.get("meta", {}).get(key)
                if val is not None:
                    groups.setdefault(str(val), []).append(r)
            if groups:
                out[f"by_{key}"] = {k: self._summarize_rows(v) for k, v in sorted(groups.items())}
        return out


def compute_depth_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_depth: float = 0.1,
    max_depth: float = 80.0,
    median_scale: bool = False,
) -> Dict[str, float]:
    """Compute AbsRel, SqRel, RMSE, RMSE_log, SILog, and delta<1.25^{1,2,3}."""
    mask = np.isfinite(gt) & np.isfinite(pred) & (gt >= min_depth) & (gt <= max_depth)
    if valid_mask is not None:
        mask &= valid_mask.astype(bool)
    n = int(mask.sum())
    if n == 0:
        return {"valid_pixels": 0}
    g = gt[mask].astype(np.float64)
    p = np.clip(pred[mask].astype(np.float64), min_depth, max_depth)
    if median_scale:
        scale = np.median(g) / max(np.median(p), 1e-6)
        p = np.clip(p * scale, min_depth, max_depth)
    thresh = np.maximum(g / p, p / g)
    d1 = float((thresh < 1.25).mean())
    d2 = float((thresh < 1.25 ** 2).mean())
    d3 = float((thresh < 1.25 ** 3).mean())
    abs_rel = float((np.abs(g - p) / g).mean())
    sq_rel = float((((g - p) ** 2) / g).mean())
    rmse = float(np.sqrt(((g - p) ** 2).mean()))
    log_diff = np.log(p) - np.log(g)
    rmse_log = float(np.sqrt((log_diff ** 2).mean()))
    silog = float(np.sqrt(max((log_diff ** 2).mean() - (log_diff.mean() ** 2), 0.0)) * 100.0)
    return {
        "valid_pixels": n,
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "rmse_log": rmse_log,
        "silog": silog,
        "delta_1": d1,
        "delta_2": d2,
        "delta_3": d3,
    }


def compute_normal_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """pred, gt: [..., 3] unit normals. Reports angular error in degrees."""
    p_norm = np.linalg.norm(pred, axis=-1, keepdims=True)
    g_norm = np.linalg.norm(gt, axis=-1, keepdims=True)
    mask = np.isfinite(pred).all(axis=-1) & np.isfinite(gt).all(axis=-1) & (g_norm[..., 0] > 0.5) & (p_norm[..., 0] > 1e-4)
    if valid_mask is not None:
        mask &= valid_mask.astype(bool)
    n = int(mask.sum())
    if n == 0:
        return {"valid_pixels": 0}
    pn = pred[mask] / np.clip(p_norm[mask], 1e-6, None)
    gn = gt[mask] / np.clip(g_norm[mask], 1e-6, None)
    cos_sim = np.clip((pn * gn).sum(axis=-1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_sim))
    return {
        "valid_pixels": n,
        "mean_deg": float(ang.mean()),
        "median_deg": float(np.median(ang)),
        "rmse_deg": float(np.sqrt((ang ** 2).mean())),
        "pct_11_25": float((ang < 11.25).mean()),
        "pct_22_5": float((ang < 22.5).mean()),
        "pct_30": float((ang < 30.0).mean()),
    }


def depth_to_normals(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Derive camera-space unit surface normals from a metric depth map and 3x3 intrinsics K."""
    h, w = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32)
    x = (u - cx) * z / max(fx, 1e-6)
    y = (v - cy) * z / max(fy, 1e-6)
    pts = np.stack([x, y, z], axis=-1)
    dz_dx = np.zeros_like(pts)
    dz_dy = np.zeros_like(pts)
    dz_dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dz_dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n = np.cross(dz_dy, dz_dx)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.clip(norm, 1e-6, None)
    flip = n[..., 2:3] > 0
    n = np.where(flip, -n, n)
    return n.astype(np.float32)


def compute_pose3d_metrics(pred_xyz: np.ndarray, gt_xyz: np.ndarray, valid: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute MPJPE (mm), median error (mm), PCK@5cm, PCK@10cm, PCK@15cm."""
    err_m = np.linalg.norm(pred_xyz - gt_xyz, axis=-1)
    if valid is not None:
        err_m = err_m[valid.astype(bool)]
    else:
        err_m = err_m.reshape(-1)
    err_m = err_m[np.isfinite(err_m)]
    if err_m.size == 0:
        return {"count": 0}
    err_mm = err_m * 1000.0
    return {
        "count": int(err_mm.size),
        "mpjpe_mm": round(float(err_mm.mean()), 3),
        "median_mm": round(float(np.median(err_mm)), 3),
        "p90_mm": round(float(np.percentile(err_mm, 90)), 3),
        "pck_5cm": round(float((err_m < 0.05).mean()), 5),
        "pck_10cm": round(float((err_m < 0.10).mean()), 5),
        "pck_15cm": round(float((err_m < 0.15).mean()), 5),
    }
