#!/usr/bin/env python3
"""Experiment 3: CounterStrike-25K-Inspired Synchronized Multi-View / Multi-Agent 3D Consistency & Cross-View SE(3) Benchmark.

Three rigorous components:
  Part A — Multi-View 3D Skeleton Triangulation & Occlusion Recovery Curve:
    Evaluates 1-view vs 2-view vs 4-view vs 8-view EXO vs (EXO + EGO) calibrated DLT triangulation
    under realistic 2D keypoint noise and real occlusion masks. Quantifies 3D MPJPE (mm), PCK@5cm/10cm,
    and Occlusion Recovery Rate (% of occluded joints recovered when scaling view count + adding EGO).
    Supports BOTH GTA6-MV-Bench synchronized multi-view rigs AND CORE4D Real 4-view reference!

  Part B — Depth-Warped Cross-View Photometric & Geometric Consistency:
    Unprojects source camera metric depth D_i -> 3D world -> projects into target camera j ->
    measures non-occluded geometric depth discrepancy (median/mean |z_proj - D_j|, % <5cm/10cm/25cm)
    and photometric warp consistency (L1, PSNR) across all synchronized EXO/EGO pairs!

  Part C — Lightweight SE(3)-Conditioned Cross-View Pose / Geometry Predictor:
    Trains a GPU neural model (ResNet34 encoder + relative camera SE(3) [6D rot + 3D trans] FiLM conditioning)
    to predict target-view 3D/2D human pose from a single source RGB view + relative SE(3),
    comparing unconditioned vs SE(3)-conditioned generalization across camera baseline angles!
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

import cv2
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

from common.datasets import discover_gta6_records, load_depth_meters, load_rgb, normalize_rgb_tensor
from common.metrics import compute_pose3d_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def project_points(pts_w: np.ndarray, K: np.ndarray, T_cw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ph = np.concatenate([pts_w, np.ones((pts_w.shape[0], 1), dtype=np.float64)], axis=-1)
    pc = (T_cw @ ph.T).T[:, :3]
    z = pc[:, 2]
    uv = (K @ pc.T).T
    u = uv[:, 0] / np.clip(z, 1e-6, None)
    v = uv[:, 1] / np.clip(z, 1e-6, None)
    return np.stack([u, v], axis=-1), z


def triangulate_point_dlt(uvs: np.ndarray, Ps: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    m = len(uvs)
    if m < 2:
        return np.full(3, np.nan, dtype=np.float64)
    A = []
    for i in range(m):
        w = 1.0 if weights is None else float(weights[i])
        u, v = float(uvs[i, 0]), float(uvs[i, 1])
        P = Ps[i]
        A.append(w * (u * P[2] - P[0]))
        A.append(w * (v * P[2] - P[1]))
    A_mat = np.asarray(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A_mat)
    X = vt[-1]
    if abs(X[3]) < 1e-8:
        return np.full(3, np.nan, dtype=np.float64)
    return X[:3] / X[3]


def evaluate_multiview_triangulation(
    frames_mv: List[Dict],
    view_budgets: List[int] = (1, 2, 4, 8),
    noise_px: float = 3.0,
    depth_noise_m: float = 0.08,
    seed: int = 42,
) -> Dict:
    rng = np.random.RandomState(seed)
    results = {}

    for budget in view_budgets:
        for include_ego in ([False, True] if budget >= 2 else [False]):
            tag = f"{budget}view_exo_plus_ego" if include_ego else f"{budget}view_exo"
            all_pred, all_gt, all_valid = [], [], []
            recovered_total = 0
            single_view_occluded_total = 0
            tested_frames = 0

            for fr in frames_mv:
                gt = np.asarray(fr["joints_3d"], dtype=np.float64)
                J = gt.shape[0]
                exo_cams = [c for c in fr["cameras"] if c.get("view_type", "exo") != "ego"]
                ego_cams = [c for c in fr["cameras"] if c.get("view_type", "exo") == "ego"]
                if len(exo_cams) < budget:
                    continue
                if include_ego and not ego_cams:
                    continue
                chosen = exo_cams[:budget] + (ego_cams[:1] if include_ego else [])
                tested_frames += 1

                cam_uvs, cam_zs, cam_vis, cam_Ps, cam_Ks, cam_Twcs = [], [], [], [], [], []
                for c in chosen:
                    K = np.asarray(c["K"], dtype=np.float64)
                    T_cw = np.asarray(c["T_cw"], dtype=np.float64)
                    W, H = int(c["width"]), int(c["height"])
                    uv, z = project_points(gt, K, T_cw)
                    inb = (z > 0.2) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                    vis = inb & (np.asarray(c["visible"], dtype=bool) if c.get("visible") is not None else True)
                    uv_noisy = uv + rng.normal(0.0, noise_px, size=uv.shape)
                    z_noisy = z + rng.normal(0.0, depth_noise_m, size=z.shape)
                    cam_uvs.append(uv_noisy)
                    cam_zs.append(z_noisy)
                    cam_vis.append(vis)
                    cam_Ps.append(K @ T_cw[:3, :])
                    cam_Ks.append(K)
                    cam_Twcs.append(np.linalg.inv(T_cw))

                occ_in_v0 = ~cam_vis[0]
                single_view_occluded_total += int(occ_in_v0.sum())

                pred = np.full((J, 3), np.nan, dtype=np.float64)
                valid = np.zeros(J, dtype=bool)
                for j in range(J):
                    v_idxs = [vi for vi in range(len(chosen)) if cam_vis[vi][j]]
                    if len(v_idxs) >= 2:
                        uvs_j = np.stack([cam_uvs[vi][j] for vi in v_idxs], axis=0)
                        Ps_j = np.stack([cam_Ps[vi] for vi in v_idxs], axis=0)
                        pt = triangulate_point_dlt(uvs_j, Ps_j)
                        if np.isfinite(pt).all():
                            pred[j] = pt
                            valid[j] = True
                            if occ_in_v0[j]:
                                recovered_total += 1
                    elif len(v_idxs) == 1 and budget == 1:
                        vi = v_idxs[0]
                        u, v = cam_uvs[vi][j]
                        z_est = max(0.2, float(cam_zs[vi][j]))
                        Kinv = np.linalg.inv(cam_Ks[vi])
                        p_c = Kinv @ np.array([u * z_est, v * z_est, z_est], dtype=np.float64)
                        p_w = (cam_Twcs[vi] @ np.array([p_c[0], p_c[1], p_c[2], 1.0]))[:3]
                        pred[j] = p_w
                        valid[j] = True

                all_pred.append(pred)
                all_gt.append(gt)
                all_valid.append(valid)

            if tested_frames == 0:
                continue
            pred_arr = np.concatenate(all_pred, axis=0)
            gt_arr = np.concatenate(all_gt, axis=0)
            val_arr = np.concatenate(all_valid, axis=0)
            m = compute_pose3d_metrics(pred_arr, gt_arr, val_arr)
            m["tested_frames"] = tested_frames
            m["joint_coverage_rate"] = round(float(val_arr.mean()), 5)
            m["single_view_occluded_joints"] = single_view_occluded_total
            m["occlusion_recovery_rate"] = (
                round(float(recovered_total / max(single_view_occluded_total, 1)), 5)
                if single_view_occluded_total > 0 else 1.0
            )
            results[tag] = m
    return results


def evaluate_crossview_depth_warp(
    pairs: List[Dict],
    occ_thresh_m: float = 0.25,
    max_depth: float = 60.0,
    stride: int = 2,
) -> Dict:
    pair_rows = []
    for pr in pairs:
        s, t = pr["src"], pr["dst"]
        rgb_s = load_rgb(s["rgb_path"]).astype(np.float32) / 255.0
        rgb_t = load_rgb(t["rgb_path"]).astype(np.float32) / 255.0
        d_s = load_depth_meters(s["depth_path"], s.get("depth_scale", 1000.0), max_depth=max_depth)
        d_t = load_depth_meters(t["depth_path"], t.get("depth_scale", 1000.0), max_depth=max_depth)
        hs, ws = d_s.shape
        ht, wt = d_t.shape
        if rgb_s.shape[:2] != (hs, ws):
            rgb_s = cv2.resize(rgb_s, (ws, hs), interpolation=cv2.INTER_LINEAR)
        if rgb_t.shape[:2] != (ht, wt):
            rgb_t = cv2.resize(rgb_t, (wt, ht), interpolation=cv2.INTER_LINEAR)

        Ks = np.asarray(s["K"], dtype=np.float64)
        Kt = np.asarray(t["K"], dtype=np.float64)
        T_t_from_s = np.linalg.inv(np.asarray(t["T_wc"], dtype=np.float64)) @ np.asarray(s["T_wc"], dtype=np.float64)

        us, vs = np.meshgrid(np.arange(0, ws, stride), np.arange(0, hs, stride))
        zs = d_s[vs, us]
        valid = (zs > 0.2) & (zs < max_depth)
        if valid.sum() < 100:
            continue
        u_v, v_v, z_v = us[valid].astype(np.float64), vs[valid].astype(np.float64), zs[valid].astype(np.float64)
        xs = (u_v - Ks[0, 2]) * z_v / Ks[0, 0]
        ys = (v_v - Ks[1, 2]) * z_v / Ks[1, 1]
        pts_s = np.stack([xs, ys, z_v, np.ones_like(z_v)], axis=-1)
        pts_t = (T_t_from_s @ pts_s.T).T[:, :3]
        zt = pts_t[:, 2]
        in_front = zt > 0.2
        ut = (Kt[0, 0] * pts_t[:, 0] / np.clip(zt, 1e-6, None)) + Kt[0, 2]
        vt = (Kt[1, 1] * pts_t[:, 1] / np.clip(zt, 1e-6, None)) + Kt[1, 2]
        inb = in_front & (ut >= 0) & (ut < wt - 1) & (vt >= 0) & (vt < ht - 1)
        if inb.sum() < 50:
            continue

        ut_i = np.round(ut[inb]).astype(int)
        vt_i = np.round(vt[inb]).astype(int)
        zt_proj = zt[inb]
        dt_samp = d_t[vt_i, ut_i]
        dt_ok = (dt_samp > 0.2) & (dt_samp < max_depth)
        if dt_ok.sum() < 50:
            continue

        dz = np.abs(zt_proj[dt_ok] - dt_samp[dt_ok])
        non_occ = dz < occ_thresh_m
        rgb_src_vals = rgb_s[vs[valid][inb][dt_ok], us[valid][inb][dt_ok]]
        rgb_dst_vals = rgb_t[vt_i[dt_ok], ut_i[dt_ok]]

        photo_l1 = float(np.abs(rgb_src_vals[non_occ] - rgb_dst_vals[non_occ]).mean()) if non_occ.any() else float("nan")
        mse = float(((rgb_src_vals[non_occ] - rgb_dst_vals[non_occ]) ** 2).mean()) if non_occ.any() else float("nan")
        psnr = float(-10.0 * np.log10(max(mse, 1e-8))) if np.isfinite(mse) else float("nan")

        R_rel = T_t_from_s[:3, :3]
        angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))))
        baseline_m = float(np.linalg.norm(T_t_from_s[:3, 3]))

        pair_rows.append({
            "src_cam": s.get("camera", "src"),
            "dst_cam": t.get("camera", "dst"),
            "baseline_m": round(baseline_m, 3),
            "angle_deg": round(angle_deg, 2),
            "overlap_pixels": int(dt_ok.sum()),
            "median_depth_err_m": round(float(np.median(dz)), 5),
            "mean_depth_err_m": round(float(dz.mean()), 5),
            "pct_within_5cm": round(float((dz < 0.05).mean()), 5),
            "pct_within_10cm": round(float((dz < 0.10).mean()), 5),
            "pct_within_25cm": round(float((dz < 0.25).mean()), 5),
            "non_occ_photo_l1": round(photo_l1, 5) if np.isfinite(photo_l1) else None,
            "non_occ_psnr_db": round(psnr, 3) if np.isfinite(psnr) else None,
        })

    if not pair_rows:
        return {"num_pairs": 0}
    summary = {"num_pairs": len(pair_rows)}
    for k in ("median_depth_err_m", "mean_depth_err_m", "pct_within_5cm", "pct_within_10cm", "pct_within_25cm", "non_occ_photo_l1", "non_occ_psnr_db"):
        vals = [r[k] for r in pair_rows if r[k] is not None]
        summary[k] = round(float(np.mean(vals)), 5) if vals else None
    summary["sample_pairs"] = pair_rows[:20]
    return summary


def se3_to_9d(T_rel: np.ndarray) -> np.ndarray:
    R = T_rel[:3, :3]
    t = T_rel[:3, 3]
    return np.concatenate([R[:, 0], R[:, 1], t], axis=0).astype(np.float32)


class CrossViewSE3PoseNet(nn.Module):
    """Predicts target-camera 3D human pose (J x 3) from source RGB + relative camera SE(3) via FiLM + concat."""

    def __init__(self, num_joints: int = 22, use_se3: bool = True):
        super().__init__()
        self.num_joints = num_joints
        self.use_se3 = use_se3
        net = torchvision.models.resnet34(weights="DEFAULT")
        self.encoder = nn.Sequential(*list(net.children())[:-1])
        self.se3_mlp = nn.Sequential(
            nn.Linear(9, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.film = nn.Linear(256, 1024)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        in_dim = 512 + (256 if use_se3 else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, num_joints * 3),
        )

    def forward(self, img: torch.Tensor, se3_9d: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(img).flatten(1)
        if self.use_se3:
            se3_emb = self.se3_mlp(se3_9d)
            gamma, beta = self.film(se3_emb).chunk(2, dim=-1)
            feat = feat * (1.0 + gamma) + beta
            feat = torch.cat([feat, se3_emb], dim=-1)
        out = self.head(feat)
        return out.view(-1, self.num_joints, 3)


class CrossViewPairDataset(Dataset):
    def __init__(self, pairs: List[Dict], img_size: Tuple[int, int] = (256, 448)):
        self.pairs = pairs
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict:
        p = self.pairs[idx]
        rgb = load_rgb(p["src_rgb_path"])
        rgb = cv2.resize(rgb, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_LINEAR)
        return {
            "image": normalize_rgb_tensor(rgb),
            "se3_9d": torch.from_numpy(p["se3_9d"].copy()).float(),
            "target_joints_cam": torch.from_numpy(p["target_joints_cam"].copy()).float(),
            "angle_deg": float(p["angle_deg"]),
        }


def run_crossview_se3_benchmark(
    train_pairs: List[Dict],
    test_pairs: List[Dict],
    device: torch.device,
    steps: int = 200,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
) -> Dict:
    num_joints = train_pairs[0]["target_joints_cam"].shape[0]
    tr_ds = CrossViewPairDataset(train_pairs)
    te_ds = CrossViewPairDataset(test_pairs)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    out_summary = {}
    for use_se3 in (False, True):
        tag = "se3_conditioned" if use_se3 else "unconditioned_baseline"
        seed_everything(seed)
        model = CrossViewSE3PoseNet(num_joints=num_joints, use_se3=use_se3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

        t0 = time.time()
        step = 0
        model.train()
        while step < steps:
            for batch in tr_loader:
                if step >= steps:
                    break
                img = batch["image"].to(device, non_blocking=True)
                se3 = batch["se3_9d"].to(device, non_blocking=True)
                gt = batch["target_joints_cam"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = model(img, se3)
                    loss = F.smooth_l1_loss(pred, gt, beta=0.05)
                loss.backward()
                opt.step()
                sched.step()
                step += 1

        model.eval()
        preds_all, gts_all, angs_all = [], [], []
        with torch.inference_mode():
            for batch in te_loader:
                img = batch["image"].to(device, non_blocking=True)
                se3 = batch["se3_9d"].to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = model(img, se3)
                preds_all.append(pred.float().cpu().numpy())
                gts_all.append(batch["target_joints_cam"].numpy())
                angs_all.extend(batch["angle_deg"].tolist())

        preds_np = np.concatenate(preds_all, axis=0)
        gts_np = np.concatenate(gts_all, axis=0)
        angs_np = np.asarray(angs_all)
        overall = compute_pose3d_metrics(preds_np, gts_np)
        # Also compute root-relative (pelvis/joint-0 centered) 3D pose MPJPE
        preds_rel = preds_np - preds_np[:, :1, :]
        gts_rel = gts_np - gts_np[:, :1, :]
        overall_root_rel = compute_pose3d_metrics(preds_rel, gts_rel)
        by_angle = {}
        for lbl, lo, hi in [("near_lt30deg", 0, 30), ("mid_30_75deg", 30, 75), ("wide_gt75deg", 75, 181)]:
            sel = (angs_np >= lo) & (angs_np < hi)
            if sel.any():
                by_angle[lbl] = {
                    "abs": compute_pose3d_metrics(preds_np[sel], gts_np[sel]),
                    "root_rel": compute_pose3d_metrics(preds_rel[sel], gts_rel[sel]),
                }
        out_summary[tag] = {
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            "steps": step,
            "train_seconds": round(time.time() - t0, 2),
            "overall": overall,
            "overall_root_rel": overall_root_rel,
            "by_baseline_angle": by_angle,
        }
        print(
            f"  [EXP3-C {tag}] Abs-MPJPE={overall['mpjpe_mm']:.1f}mm | RootRel-MPJPE={overall_root_rel['mpjpe_mm']:.1f}mm | PCK@10cm={overall_root_rel['pck_10cm']:.3f}",
            flush=True,
        )
    return out_summary


def load_core4d_multiview_reference(core4d_meta_path: str | Path, max_seqs: int = 30) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Build synchronized 4-view triangulation + cross-view SE(3) pairs from CORE4D Real SMPL-X GT."""
    meta = json.loads(Path(core4d_meta_path).read_text(encoding="utf-8"))
    mot_root = Path("./data/core4d/human_object_motions/human_object_motions")
    JOINT_IDX = np.arange(22)

    def build_for_split(rows: List[Dict], limit: int) -> Tuple[List[Dict], List[Dict]]:
        grouped: Dict[Tuple[str, str], List[Dict]] = {}
        for r in rows:
            grouped.setdefault((r["date"], r["seq"]), []).append(r)

        mv_frames = []
        cv_pairs = []
        for (date, seq), items in sorted(grouped.items())[:limit]:
            items = sorted(items, key=lambda x: x["camera"])
            if len(items) < 4:
                continue
            p1_path = mot_root / date / seq / "person1_poses.npz"
            p2_path = mot_root / date / seq / "person2_poses.npz"
            if not p1_path.is_file() or not p2_path.is_file():
                continue
            p1_j = np.load(p1_path, allow_pickle=True)["arr_0"].item()["joints"]
            p2_j = np.load(p2_path, allow_pickle=True)["arr_0"].item()["joints"]
            m_idx = min(int(items[0]["motion_idx"]), len(p1_j) - 1, len(p2_j) - 1)
            j1 = p1_j[m_idx, JOINT_IDX]
            j2 = p2_j[m_idx, JOINT_IDX]
            joints_both = np.concatenate([j1, j2], axis=0)

            cams = []
            for r in items:
                T_wc = np.loadtxt(r["extrinsic_path"])
                T_cw = np.linalg.inv(T_wc)
                intr = json.loads(Path(r["intrinsic_path"]).read_text())
                K = np.array(intr["intrinsic_matrix"], dtype=np.float64).reshape(3, 3).T
                m = cv2.imread(r["mask_human_path"], cv2.IMREAD_GRAYSCALE) > 0
                uv, z = project_points(joints_both, K, T_cw)
                u_i = np.clip(np.round(uv[:, 0]).astype(int), 0, r["width"] - 1)
                v_i = np.clip(np.round(uv[:, 1]).astype(int), 0, r["height"] - 1)
                inb = (z > 0.2) & (uv[:, 0] >= 0) & (uv[:, 0] < r["width"]) & (uv[:, 1] >= 0) & (uv[:, 1] < r["height"])
                vis = inb & m[v_i, u_i]
                cams.append({
                    "id": r["camera"],
                    "view_type": "exo",
                    "K": K,
                    "T_wc": T_wc,
                    "T_cw": T_cw,
                    "width": r["width"],
                    "height": r["height"],
                    "rgb_path": r["rgb_path"],
                    "visible": vis,
                })
            mv_frames.append({"id": f"{date}/{seq}", "joints_3d": joints_both, "cameras": cams})

            for ci in cams:
                for cj in cams:
                    if ci["id"] == cj["id"]:
                        continue
                    T_rel = cj["T_cw"] @ ci["T_wc"]
                    R_rel = T_rel[:3, :3]
                    ang = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))))
                    j1_h = np.concatenate([j1, np.ones((j1.shape[0], 1))], axis=-1)
                    j1_cam = (cj["T_cw"] @ j1_h.T).T[:, :3].astype(np.float32)
                    cv_pairs.append({
                        "src_rgb_path": ci["rgb_path"],
                        "se3_9d": se3_to_9d(T_rel),
                        "target_joints_cam": j1_cam,
                        "angle_deg": ang,
                    })
        return mv_frames, cv_pairs

    tr_mv, tr_pairs = build_for_split(meta["train"], max_seqs)
    te_mv, te_pairs = build_for_split(meta["test"], max_seqs)
    return te_mv, tr_pairs, te_pairs


def build_gta6_multiview_groups(records: List[Dict]) -> Tuple[List[Dict], List[Dict], List[Dict], List[Dict]]:
    """Group ONLY frozen synchronized multi-view captures (excluding temporal dynamic bursts)."""
    DYNAMIC_ONLY_SEQS = {"04_solo_dynamic_dance", "07_duo_dynamic_interaction", "bm06_gym_duo_dynamic_motion"}
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for r in records:
        if r.get("K") is None or r.get("world_from_camera") is None:
            continue
        seq = r.get("scene_id", "scene_0")
        fid = str(r.get("frame_id", ""))
        if seq in DYNAMIC_ONLY_SEQS or fid.startswith("dyn_"):
            continue
        groups.setdefault((seq, str(r.get("timestamp", "0"))), []).append(r)

    mv_frames, warp_pairs, all_cv_pairs = [], [], []
    for (sc, ts), cams_raw in sorted(groups.items()):
        if len(cams_raw) < 2:
            continue
        # Match actors consistently across all views in this frozen scene using instance_id
        # Use canonical sorted bone list from the first view that has actors
        ref_actors = None
        for r in cams_raw:
            if r.get("actors"):
                ref_actors = sorted(r["actors"], key=lambda a: int(a.get("instance_id") or 0))
                break
        joints_3d = None
        if ref_actors:
            joints_3d = np.concatenate([np.asarray(a["joints_3d"], dtype=np.float64) for a in ref_actors], axis=0)
        else:
            for r in cams_raw:
                if r.get("skeletons_3d") is not None:
                    arr = np.asarray(r["skeletons_3d"], dtype=np.float64).reshape(-1, 3)
                    if len(arr) > 0:
                        joints_3d = arr
                        break

        cams = []
        for r in cams_raw:
            K = np.asarray(r["K"], dtype=np.float64).reshape(3, 3)
            T_wc = np.asarray(r["world_from_camera"], dtype=np.float64).reshape(4, 4)
            T_cw = np.linalg.inv(T_wc)
            res = r.get("resolution")
            if res and len(res) == 2:
                w, h = int(res[0]), int(res[1])
            else:
                img = cv2.imread(r["rgb_path"])
                h, w = img.shape[:2] if img is not None else (1080, 1920)
            # Compute physically grounded joint visibility via depth-buffer occlusion + in-bounds + mask!
            vis = None
            if joints_3d is not None and r.get("depth_path") and os.path.isfile(r["depth_path"]):
                d_map = load_depth_meters(r["depth_path"], depth_scale=1.0, max_depth=100.0)
                uv, z = project_points(joints_3d, K, T_cw)
                u_i = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
                v_i = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
                inb = (z > 0.25) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                d_surf = d_map[v_i, u_i]
                # A bone center lies ~5-20cm behind skin surface; >0.35m behind surface means occluded by another limb/person/wall!
                not_occluded = (d_surf > 0.1) & ((z - d_surf) < 0.35)
                vis = inb & not_occluded
            cams.append({
                "id": r["camera"],
                "camera": r["camera"],
                "view_type": r.get("view_type", "exo"),
                "K": K,
                "T_wc": T_wc,
                "T_cw": T_cw,
                "width": w,
                "height": h,
                "rgb_path": r["rgb_path"],
                "depth_path": r.get("depth_path"),
                "depth_scale": r.get("depth_scale", 1.0),
                "visible": vis,
            })

        if joints_3d is not None and len(joints_3d) > 0:
            mv_frames.append({"id": f"{sc}_{ts}", "joints_3d": joints_3d, "cameras": cams})

        # Evaluate cross-view depth warp across EXO-EXO and EXO-EGO pairs
        with_depth = [c for c in cams if c.get("depth_path") and os.path.isfile(c["depth_path"])]
        for i in range(len(with_depth)):
            for j in range(i + 1, min(len(with_depth), i + 4)):
                warp_pairs.append({"src": with_depth[i], "dst": with_depth[j]})

        # Cross-view SE(3) pose pairs using primary actor's first 24 canonical joints (root-anchored)
        if ref_actors and len(ref_actors[0]["joints_3d"]) >= 24:
            j_sub = np.asarray(ref_actors[0]["joints_3d"][:24], dtype=np.float64)
            jh = np.concatenate([j_sub, np.ones((j_sub.shape[0], 1))], axis=-1)
            for ci in cams:
                for cj in cams:
                    if ci["id"] == cj["id"]:
                        continue
                    T_rel = cj["T_cw"] @ ci["T_wc"]
                    R_rel = T_rel[:3, :3]
                    ang = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))))
                    j_cam = (cj["T_cw"] @ jh.T).T[:, :3].astype(np.float32)
                    all_cv_pairs.append({
                        "scene_id": sc,
                        "src_rgb_path": ci["rgb_path"],
                        "se3_9d": se3_to_9d(T_rel),
                        "target_joints_cam": j_cam,
                        "angle_deg": ang,
                    })

    # Scene-disjoint train/test split for Part C: hold out bm04, bm05, bm07!
    test_scene_set = {"bm04_cafe_trio_sunset", "bm05_vice_neon_night_trio", "bm07_street_combat_overcast"}
    tr_p = [p for p in all_cv_pairs if p["scene_id"] not in test_scene_set]
    te_p = [p for p in all_cv_pairs if p["scene_id"] in test_scene_set]
    if not tr_p or not te_p:
        scenes = sorted(set(p["scene_id"] for p in all_cv_pairs))
        t_sc = scenes[-1] if scenes else ""
        tr_p = [p for p in all_cv_pairs if p["scene_id"] != t_sc]
        te_p = [p for p in all_cv_pairs if p["scene_id"] == t_sc]
    return mv_frames, warp_pairs, tr_p, te_p


def main():
    parser = argparse.ArgumentParser(description="Exp 3: CS-25K Multi-View 3D Consistency & Cross-View SE(3) Benchmark")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--source", choices=("gta6", "core4d_ref"), default="gta6")
    parser.add_argument("--core4d-meta", type=str, default=str(SUITE_ROOT / "core4d_real_split/metadata.json"))
    parser.add_argument("--gta6-root", type=str, default="./data/leonida4d")
    parser.add_argument("--gta6-manifest", type=str, default=None)
    parser.add_argument("--noise-px", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    report = {
        "experiment": "exp3_cs2_multiview_3d_consistency_and_se3_pose",
        "source": args.source,
        "noise_px": args.noise_px,
        "seed": args.seed,
    }

    if args.source == "core4d_ref":
        mv_frames, tr_pairs, te_pairs = load_core4d_multiview_reference(args.core4d_meta)
        report["part_a_triangulation"] = evaluate_multiview_triangulation(
            mv_frames, view_budgets=[1, 2, 3, 4], noise_px=args.noise_px, seed=args.seed
        )
        report["part_b_depth_warp"] = {"note": "CORE4D allocentric mp4 split has no dense metric depth maps; Part B runs on GTA6-MV-Bench."}
        if tr_pairs and te_pairs:
            report["part_c_crossview_se3_pose"] = run_crossview_se3_benchmark(
                tr_pairs, te_pairs, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
    else:
        records = discover_gta6_records(args.gta6_root, args.gta6_manifest)
        mv_frames, warp_pairs, tr_pairs, te_pairs = build_gta6_multiview_groups(records)
        if mv_frames:
            report["part_a_triangulation"] = evaluate_multiview_triangulation(
                mv_frames, view_budgets=[1, 2, 4, 6, 8], noise_px=args.noise_px, seed=args.seed
            )
        if warp_pairs:
            report["part_b_depth_warp"] = evaluate_crossview_depth_warp(warp_pairs)
        if tr_pairs and te_pairs:
            report["part_c_crossview_se3_pose"] = run_crossview_se3_benchmark(
                tr_pairs, te_pairs, device, steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[EXP3 DONE] Saved report to {args.out_json}")
    if "part_a_triangulation" in report:
        print("Part A summary:", json.dumps(report["part_a_triangulation"], indent=2))


if __name__ == "__main__":
    main()
