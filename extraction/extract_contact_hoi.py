#!/usr/bin/env python3
"""
Fine-Grained 4D Hand-Object Interaction (HOI) Contact & Surface Physics Extractor for Leonida-4D.

Upgrades coarse 3D OBBs into millimeter-precision surface-contact physics:
  1. Normal-Guided Multi-Frame Canonical Surface Fusion:
     - Back-projects object surface pixels (combining object_mask + G-Buffer non-skin recovery
       inside gripped hand regions) across all frames into canonical object coordinates
       p_local = R_obj^T (p_world - t_obj), along with verified outward surface normals
       n_local = R_obj^T n_world (auto-verified against depth-gradient surface normals).
     - Filters by multi-frame voxel support, directional normal coherence, and 3D 26-connected
       component clustering around the object core.
     - Computes PCA-aligned tight Oriented Bounding Boxes (OBB), principal axes, local thickness,
       and exports high-resolution oriented .ply point clouds (both albedo and contact-heatmap).
  2. Per-Phalanx & Per-Fingertip Contact Analysis (21 landmarks/hand x 2 hands = 42 total):
     - Exact nearest-surface millimeter distances, signed distances via dot(p - p_nn, n_nn),
       penetration / surface-contact / near-contact classification, soft Gaussian contact
       probabilities (sigma=10mm, 20mm), and per-surface-point finger contact heatmaps.
     - Pre-contact kinematics: hand-to-object relative velocity (m/s), approach speed (m/s),
       Time-to-Contact (TTC, s), and bimanual stabilizer-vs-actuator role classification.
     - Grasp taxonomy classification and antipodal force-closure stability proxy scores.
  3. High-Resolution Multi-Panel Diagnostic Visualization (pure NumPy + OpenCV + PIL).
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FINGER_NAMES = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")
PHALANX_NAMES = ("MCP", "PIP", "DIP", "TIP")


def build_landmark_names() -> list[str]:
    names: list[str] = []
    for side in ("L", "R"):
        names.append(f"{side}_WRIST")
        for fn in FINGER_NAMES:
            for pn in PHALANX_NAMES:
                names.append(f"{side}_{fn}_{pn}")
    return names


LANDMARK_NAMES = build_landmark_names()
NUM_LANDMARKS_PER_HAND = 21
NUM_LANDMARKS_TOTAL = 42


def euler_zxy_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Verified intrinsic Z-X-Y Euler rotation matrix (matches RAGE forward_vec +Y to 1.5e-7)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return Rz @ Rx @ Ry


def camera_matrices_from_ann(ann: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (K 3x3, T_wc 4x4 OpenCV camera-to-world) verified to 0.498 px."""
    cam = ann["camera"]
    w, h = ann["resolution"]
    if "K" in cam:
        K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
    else:
        fov_deg = float(cam.get("fov_deg", 50.0))
        fy = (0.5 * h) / math.tan(math.radians(fov_deg) * 0.5)
        fx = fy
        K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    w2v = np.asarray(cam["world_to_view"], dtype=np.float64).reshape(4, 4)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    T_cw = flip @ w2v.T
    T_wc = np.linalg.inv(T_cw)
    return K, T_wc


def verify_normal_space(depth: np.ndarray, n_raw: np.ndarray, K: np.ndarray, T_wc: np.ndarray) -> dict[str, Any]:
    """
    Verify empirically whether G-Buffer normal/*.npy is in world space or OpenCV/RAGE camera space
    by comparing against depth-gradient surface normals on smooth pixels.
    """
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # Subsample stride 2 for speed (~500k pixels)
    d = depth[::2, ::2].astype(np.float64)
    nr = n_raw[::2, ::2].astype(np.float64)
    Hs, Ws = d.shape
    u, v = np.meshgrid(np.arange(Ws, dtype=np.float64) * 2.0, np.arange(Hs, dtype=np.float64) * 2.0)
    P_cam = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)

    dP_du = P_cam[1:-1, 2:] - P_cam[1:-1, :-2]
    dP_dv = P_cam[2:, 1:-1] - P_cam[:-2, 1:-1]
    n_cv = np.cross(dP_dv, dP_du)
    nn = np.linalg.norm(n_cv, axis=-1, keepdims=True)
    dz_u = np.abs(d[1:-1, 2:] - d[1:-1, :-2])
    dz_v = np.abs(d[2:, 1:-1] - d[:-2, 1:-1])
    nr_c = nr[1:-1, 1:-1]
    nr_norm = np.linalg.norm(nr_c, axis=-1)

    valid = (
        (nn[..., 0] > 1e-6)
        & np.isfinite(d[1:-1, 1:-1])
        & (d[1:-1, 1:-1] > 0.4)
        & (d[1:-1, 1:-1] < 15.0)
        & (dz_u < 0.08)
        & (dz_v < 0.08)
        & (nr_norm > 0.5)
    )
    if int(valid.sum()) < 100:
        return {"space": "world", "world_med_cos": None, "cam_med_cos": None, "valid_pixels": int(valid.sum())}

    n_cv = n_cv / np.maximum(nn, 1e-8)
    view_dir = -P_cam[1:-1, 1:-1]
    n_cv[np.sum(n_cv * view_dir, axis=-1) < 0] *= -1.0

    n_cv_v = n_cv[valid]
    nr_v = nr_c[valid] / nr_norm[valid, None]
    n_world_v = (T_wc[:3, :3] @ n_cv_v.T).T

    world_cos = float(np.median(np.sum(nr_v * n_world_v, axis=-1)))
    cam_cos = float(np.median(np.sum(nr_v * n_cv_v, axis=-1)))
    rage_view_v = (np.diag([1.0, -1.0, -1.0]) @ n_cv_v.T).T
    rage_view_cos = float(np.median(np.sum(nr_v * rage_view_v, axis=-1)))

    best_space = "world"
    best_cos = world_cos
    if cam_cos > best_cos:
        best_space, best_cos = "opencv_cam", cam_cos
    if rage_view_cos > best_cos:
        best_space, best_cos = "rage_view", rage_view_cos
    return {
        "space": best_space,
        "world_med_cos": round(world_cos, 4),
        "cam_med_cos": round(cam_cos, 4),
        "rage_view_med_cos": round(rage_view_cos, 4),
        "valid_pixels": int(valid.sum()),
    }


def normals_to_world(n_raw: np.ndarray, space: str, R_wc: np.ndarray) -> np.ndarray:
    """Convert raw G-Buffer normals (N, 3) into unit world-space normals."""
    norms = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n_u = n_raw / np.maximum(norms, 1e-8)
    if space == "world":
        return n_u
    if space == "opencv_cam":
        return (R_wc @ n_u.T).T
    if space == "rage_view":
        n_cv = (np.diag([1.0, -1.0, -1.0]) @ n_u.T).T
        return (R_wc @ n_cv.T).T
    return n_u


def voxel_connected_components(pts: np.ndarray, grid_m: float = 0.015) -> tuple[np.ndarray, int]:
    """Fast 3D 26-connected components on a coarse voxel grid (pure NumPy + deque)."""
    if len(pts) == 0:
        return np.zeros((0,), dtype=np.int32), 0
    g = np.floor(pts / grid_m).astype(np.int64)
    ug, inv = np.unique(g, axis=0, return_inverse=True)
    cell_to_id = {tuple(c): i for i, c in enumerate(ug)}
    visited = np.zeros(len(ug), dtype=bool)
    comp_id = np.full(len(ug), -1, dtype=np.int32)
    nbrs = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    cid = 0
    for i in range(len(ug)):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp_id[i] = cid
        while q:
            u = q.popleft()
            cx, cy, cz = int(ug[u, 0]), int(ug[u, 1]), int(ug[u, 2])
            for dx, dy, dz in nbrs:
                nid = cell_to_id.get((cx + dx, cy + dy, cz + dz))
                if nid is not None and not visited[nid]:
                    visited[nid] = True
                    comp_id[nid] = cid
                    q.append(nid)
        cid += 1
    return comp_id[inv], cid


def compute_pca_obb(pts: np.ndarray) -> dict[str, Any]:
    """
    Compute PCA-aligned tight Oriented Bounding Box (OBB), principal axes, and local thickness
    from fused canonical object surface points (N, 3).
    """
    if len(pts) < 4:
        return {
            "center_local_m": [0.0, 0.0, 0.0],
            "extents_m": [0.0, 0.0, 0.0],
            "extents_p1_p99_m": [0.0, 0.0, 0.0],
            "local_thickness_mm": 0.0,
            "local_thickness_p5_p95_mm": 0.0,
            "axes_local": np.eye(3).tolist(),
            "eigenvalues_m2": [0.0, 0.0, 0.0],
            "obb_volume_cm3": 0.0,
            "coarse_sphere_volume_cm3": round((4.0 / 3.0) * math.pi * (0.24 ** 3) * 1e6, 2),
            "volume_reduction_vs_coarse_x": 0.0,
            "corners_local_m": [],
        }

    mean_p = np.mean(pts, axis=0)
    centered = pts - mean_p[None, :]
    cov = (centered.T @ centered) / max(len(pts) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    V = eigvecs[:, order]  # columns are principal axes [v1, v2, v3]
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0

    proj = centered @ V  # (N, 3)
    p_min = proj.min(axis=0)
    p_max = proj.max(axis=0)
    ext = p_max - p_min
    p1 = np.percentile(proj, 1, axis=0)
    p99 = np.percentile(proj, 99, axis=0)
    ext_98 = p99 - p1
    p5 = np.percentile(proj, 5, axis=0)
    p95 = np.percentile(proj, 95, axis=0)

    center_pca = 0.5 * (p_min + p_max)
    center_local = mean_p + V @ center_pca

    # 8 OBB corners in canonical local coordinates
    half = 0.5 * ext
    signs = np.array(
        [
            [-1, -1, -1], [+1, -1, -1], [+1, +1, -1], [-1, +1, -1],
            [-1, -1, +1], [+1, -1, +1], [+1, +1, +1], [-1, +1, +1],
        ],
        dtype=np.float64,
    )
    corners_local = center_local[None, :] + (signs * half[None, :]) @ V.T

    vol_cm3 = float(ext[0] * ext[1] * ext[2] * 1e6)
    coarse_vol_cm3 = (4.0 / 3.0) * math.pi * (0.24 ** 3) * 1e6  # 57,905.84 cm^3

    return {
        "center_local_m": [round(float(x), 5) for x in center_local],
        "extents_m": [round(float(x), 5) for x in ext],
        "extents_mm": [round(float(x * 1000.0), 2) for x in ext],
        "extents_p1_p99_m": [round(float(x), 5) for x in ext_98],
        "local_thickness_mm": round(float(ext[2] * 1000.0), 2),
        "local_thickness_p5_p95_mm": round(float((p95[2] - p5[2]) * 1000.0), 2),
        "axes_local": [[round(float(v), 6) for v in row] for row in V],
        "eigenvalues_m2": [round(float(e), 7) for e in eigvals],
        "obb_volume_cm3": round(vol_cm3, 2),
        "coarse_sphere_volume_cm3": round(coarse_vol_cm3, 2),
        "volume_reduction_vs_coarse_x": round(coarse_vol_cm3 / max(vol_cm3, 1e-3), 2),
        "corners_local_m": [[round(float(v), 5) for v in c] for c in corners_local],
    }


def write_oriented_ply(path: Path, pts: np.ndarray, nrm: np.ndarray, cols: np.ndarray) -> None:
    """Write ASCII PLY point cloud with x, y, z, nx, ny, nz, red, green, blue."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for p, n, c in zip(pts, nrm, cols):
            f.write(
                f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} "
                f"{n[0]:.5f} {n[1]:.5f} {n[2]:.5f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
            )


def heatmap_rgb(intensity: np.ndarray, base_rgb: np.ndarray | None = None) -> np.ndarray:
    """
    Map normalized contact intensity in [0, 1] to vivid Turbo-style scientific heatmap RGB,
    blending untouched surfaces smoothly with muted albedo/cool slate so hot grasp patches pop.
    """
    val = np.clip(intensity, 0.0, 1.0)
    u8 = (val * 255.0).astype(np.uint8).reshape(-1, 1)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO).reshape(-1, 3)
    cmap_rgb = bgr[:, ::-1].astype(np.float64)

    if base_rgb is None:
        base = np.full((len(val), 3), [55.0, 68.0, 88.0], dtype=np.float64)
    else:
        # Cool-desaturated base geometry for zero-contact regions
        lum = 0.299 * base_rgb[:, 0] + 0.587 * base_rgb[:, 1] + 0.114 * base_rgb[:, 2]
        base = np.stack([lum * 0.45 + 32.0, lum * 0.50 + 40.0, lum * 0.62 + 56.0], axis=1)

    alpha = np.clip(val ** 0.65, 0.0, 1.0)[:, None]
    out = base * (1.0 - alpha) + cmap_rgb * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def extract_hand_landmarks_world(bones: dict, side: str, tip_ratio: float = 0.60) -> np.ndarray | None:
    """
    Extract 21 world-space hand landmarks for one hand (L or R):
      [0] WRIST (SKEL_{side}_HAND)
      For f in 0..4 (THUMB, INDEX, MIDDLE, RING, PINKY):
        [1+4f] MCP (FINGER{f}0)
        [2+4f] PIP (FINGER{f}1)
        [3+4f] DIP (FINGER{f}2)
        [4+4f] TIP (extrapolated cleanly along distal phalanx vector: DIP + tip_ratio * (DIP - PIP))
    """
    w = bones.get(f"SKEL_{side}_HAND", {}).get("world")
    if w is None:
        return None
    pts = [np.asarray(w, dtype=np.float64)]
    for f in range(5):
        b0 = bones.get(f"SKEL_{side}_FINGER{f}0", {}).get("world")
        b1 = bones.get(f"SKEL_{side}_FINGER{f}1", {}).get("world")
        b2 = bones.get(f"SKEL_{side}_FINGER{f}2", {}).get("world")
        if b0 is None or b1 is None or b2 is None:
            return None
        p0 = np.asarray(b0, dtype=np.float64)
        p1 = np.asarray(b1, dtype=np.float64)
        p2 = np.asarray(b2, dtype=np.float64)
        d12 = p2 - p1
        # Clamp extrapolated distal tip length to plausible anatomical range [10mm, 34mm]
        dlen = float(np.linalg.norm(d12))
        if dlen > 1e-6:
            tip_len = float(np.clip(tip_ratio * dlen, 0.010, 0.034))
            tip = p2 + (d12 / dlen) * tip_len
        else:
            tip = p2.copy()
        pts.extend([p0, p1, p2, tip])
    return np.stack(pts, axis=0)


def extract_both_hands_world(bones: dict, tip_ratio: float = 0.60) -> np.ndarray:
    """Return (42, 3) float64 world landmarks (21 L + 21 R), NaN where missing."""
    out = np.full((NUM_LANDMARKS_TOTAL, 3), np.nan, dtype=np.float64)
    lm_l = extract_hand_landmarks_world(bones, "L", tip_ratio=tip_ratio)
    lm_r = extract_hand_landmarks_world(bones, "R", tip_ratio=tip_ratio)
    if lm_l is not None:
        out[:NUM_LANDMARKS_PER_HAND] = lm_l
    if lm_r is not None:
        out[NUM_LANDMARKS_PER_HAND:] = lm_r
    return out


def compute_nearest_surface(
    lm_local: np.ndarray,
    surf_pts: np.ndarray,
    surf_nrm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Euclidean nearest-surface distance (mm) and signed distance (mm) via dot(p - p_nn, n_nn)
    for (42, 3) landmarks against (N, 3) canonical oriented surface points.
    Chunked to keep peak RAM tiny even for large surfaces.
    """
    M = len(lm_local)
    N = len(surf_pts)
    nn_idx = np.full(M, -1, dtype=np.int32)
    dist_mm = np.full(M, np.nan, dtype=np.float64)
    signed_mm = np.full(M, np.nan, dtype=np.float64)
    if N == 0:
        return nn_idx, dist_mm, signed_mm

    valid = np.all(np.isfinite(lm_local), axis=1)
    if not np.any(valid):
        return nn_idx, dist_mm, signed_mm

    q = lm_local[valid]  # (Mv, 3)
    best_d2 = np.full(len(q), np.inf, dtype=np.float64)
    best_i = np.zeros(len(q), dtype=np.int32)

    chunk = 4096
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        sp = surf_pts[s:e]  # (C, 3)
        diff = q[:, None, :] - sp[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)  # (Mv, C)
        loc_i = np.argmin(d2, axis=1)
        loc_d2 = d2[np.arange(len(q)), loc_i]
        better = loc_d2 < best_d2
        best_d2[better] = loc_d2[better]
        best_i[better] = loc_i[better] + s

    v_dist_mm = np.sqrt(best_d2) * 1000.0
    delta = q - surf_pts[best_i]
    v_sd_mm = np.sum(delta * surf_nrm[best_i], axis=1) * 1000.0

    nn_idx[valid] = best_i
    dist_mm[valid] = v_dist_mm
    signed_mm[valid] = v_sd_mm
    return nn_idx, dist_mm, signed_mm


def compute_antipodal_scores(
    lm_local: np.ndarray,
    nn_idx: np.ndarray,
    dist_mm: np.ndarray,
    signed_mm: np.ndarray,
    surf_nrm: np.ndarray,
    near_thresh_mm: float = 40.0,
    sigma_broad_mm: float = 20.0,
) -> tuple[float, float, float]:
    """
    Compute antipodal force-closure proxy scores across contacting/near-contacting finger pairs:
      1) raw_antipodal: max(-dot(n_i, n_j)) over directly observed canonical surface normals.
      2) eff_antipodal: signed-side-aware max(-dot(n_eff_i, n_eff_j)) where n_eff_i = sign(sd_i) * n_i
         for opposing-side grips on thin single-side-observed objects (e.g., thumb on front screen
         vs fingers on back of a smartphone slab).
      3) weighted_antipodal: Gaussian-confidence weighted max(sqrt(w_i * w_j) * max(0, -dot(n_eff_i, n_eff_j))).
    """
    # Exclude wrists (indices 0 and 21) for finger opposition stability
    finger_mask = np.ones(NUM_LANDMARKS_TOTAL, dtype=bool)
    finger_mask[0] = False
    finger_mask[NUM_LANDMARKS_PER_HAND] = False

    active = finger_mask & np.isfinite(dist_mm) & (dist_mm <= near_thresh_mm) & (nn_idx >= 0)
    idxs = np.where(active)[0]
    if len(idxs) < 2:
        return 0.0, 0.0, 0.0

    # Collapse per (hand, finger) by taking the closest landmark of each distinct finger
    # so opposing pairs must come from distinct fingers (e.g., thumb vs index, or L vs R)!
    finger_best: dict[int, int] = {}
    for k in idxs:
        hand_idx = 0 if k < NUM_LANDMARKS_PER_HAND else 1
        local_k = k - hand_idx * NUM_LANDMARKS_PER_HAND
        f_id = hand_idx * 5 + (local_k - 1) // 4
        if f_id not in finger_best or dist_mm[k] < dist_mm[finger_best[f_id]]:
            finger_best[f_id] = int(k)

    rep = list(finger_best.values())
    if len(rep) < 2:
        return 0.0, 0.0, 0.0

    n_raw = surf_nrm[nn_idx[rep]]  # (K, 3)
    sd_rep = signed_mm[rep]
    signs = np.where(sd_rep < -1.5, -1.0, 1.0)
    n_eff = n_raw * signs[:, None]
    w_rep = np.exp(-0.5 * (dist_mm[rep] / sigma_broad_mm) ** 2)

    dot_raw = -(n_raw @ n_raw.T)
    dot_eff = -(n_eff @ n_eff.T)
    np.fill_diagonal(dot_raw, 0.0)
    np.fill_diagonal(dot_eff, 0.0)
    w_mat = np.sqrt(np.outer(w_rep, w_rep))
    np.fill_diagonal(w_mat, 0.0)

    raw_score = float(np.clip(np.max(dot_raw), 0.0, 1.0))
    eff_score = float(np.clip(np.max(dot_eff), 0.0, 1.0))
    weighted_score = float(np.clip(np.max(np.maximum(0.0, dot_eff) * w_mat), 0.0, 1.0))
    return raw_score, eff_score, weighted_score


def distinct_fingers_within(dist_mm_hand: np.ndarray, thresh_mm: float) -> tuple[int, list[str]]:
    """Return count and names of distinct fingers (0..4) having any phalanx/tip <= thresh_mm."""
    touched: list[str] = []
    for f in range(5):
        seg = dist_mm_hand[1 + 4 * f : 1 + 4 * (f + 1)]
        if np.any(np.isfinite(seg) & (seg <= thresh_mm)):
            touched.append(FINGER_NAMES[f])
    return len(touched), touched


def classify_grasp_taxonomy(
    dist_mm: np.ndarray,
    signed_mm: np.ndarray,
    eff_antipodal: float,
    lr_wrist_dist_mm: float,
    ttc_min_s: float,
    action_str: str,
    owner_actor_id: int,
    actor_id: int,
    obj_thickness_mm: float,
    near_thresh_mm: float = 40.0,
) -> str:
    """Physically grounded grasp taxonomy classifier from millimeter finger distances & opposition."""
    dL = dist_mm[:NUM_LANDMARKS_PER_HAND]
    dR = dist_mm[NUM_LANDMARKS_PER_HAND:]
    min_L = float(np.nanmin(dL)) if np.any(np.isfinite(dL)) else math.inf
    min_R = float(np.nanmin(dR)) if np.any(np.isfinite(dR)) else math.inf
    min_all = min(min_L, min_R)

    fL_n, fL_names = distinct_fingers_within(dL, near_thresh_mm)
    fR_n, fR_names = distinct_fingers_within(dR, near_thresh_mm)
    both_near = (min_L <= near_thresh_mm) and (min_R <= near_thresh_mm)
    act_low = action_str.lower()
    is_weapon_ctx = any(k in act_low for k in ("weapon", "draw", "fire", "reload", "aim")) or (
        owner_actor_id == actor_id and owner_actor_id > 0
    )
    is_phone_ctx = any(k in act_low for k in ("phone", "selfie")) or (0.0 < obj_thickness_mm <= 32.0)

    if min_all > near_thresh_mm:
        if (min_all <= 250.0) or (math.isfinite(ttc_min_s) and ttc_min_s <= 3.0):
            return "approach"
        return "no_contact"

    if is_weapon_ctx and (both_near or (min_all <= 35.0 and math.isfinite(lr_wrist_dist_mm) and lr_wrist_dist_mm <= 220.0)):
        return "two_hand_weapon_aim"

    if both_near and (fL_n >= 1 and fR_n >= 1):
        return "bimanual_cradle"

    # Single-hand grasp analysis on the closer hand
    dom_n, dom_names = (fR_n, fR_names) if min_R <= min_L else (fL_n, fL_names)
    has_thumb = "THUMB" in dom_names
    has_index_or_mid = ("INDEX" in dom_names) or ("MIDDLE" in dom_names)
    has_ring_or_pinky = ("RING" in dom_names) or ("PINKY" in dom_names)

    if is_phone_ctx and has_thumb and dom_n >= 3 and eff_antipodal >= 0.65:
        return "phone_palm_hold"
    if has_thumb and has_index_or_mid and (not has_ring_or_pinky) and dom_n <= 3:
        return "precision_pinch"
    if dom_n >= 3:
        return "power_wrap"
    return "light_touch_or_support"


def classify_bimanual_role(
    min_L_mm: float,
    min_R_mm: float,
    spd_L: float,
    spd_R: float,
    ttc_L: float,
    ttc_R: float,
    near_thresh_mm: float = 40.0,
) -> str:
    """Classify stabilizer vs actuator bimanual coordination role from speed + surface contact."""
    cL = math.isfinite(min_L_mm) and (min_L_mm <= near_thresh_mm)
    cR = math.isfinite(min_R_mm) and (min_R_mm <= near_thresh_mm)
    sL = spd_L if math.isfinite(spd_L) else 0.0
    sR = spd_R if math.isfinite(spd_R) else 0.0

    if cL and cR:
        if sL < 0.15 and sR < 0.15:
            return "bimanual_symmetric_hold"
        if sL <= sR * 0.70:
            return "L_stabilizer_R_actuator"
        if sR <= sL * 0.70:
            return "R_stabilizer_L_actuator"
        return "bimanual_co_manipulation"
    if cR and not cL:
        if (math.isfinite(ttc_L) and ttc_L < 3.0) or (min_L_mm <= 260.0 and sL > 0.12):
            return "R_stabilizer_L_actuator"
        return "unimanual_R_hold"
    if cL and not cR:
        if (math.isfinite(ttc_R) and ttc_R < 3.0) or (min_R_mm <= 260.0 and sR > 0.12):
            return "L_stabilizer_R_actuator"
        return "unimanual_L_hold"

    app_L = math.isfinite(ttc_L) and ttc_L < 4.0
    app_R = math.isfinite(ttc_R) and ttc_R < 4.0
    if app_L and app_R:
        return "bimanual_approach"
    if app_L or app_R:
        return "unimanual_approach"
    return "no_interaction"


def estimate_episode_dt(parsed_anns: list[tuple[str, dict]], default_fps: float = 5.0) -> tuple[float, int]:
    """Infer effective frame interval dt (seconds) from object displacement / speed_mps."""
    dts: list[float] = []
    prev_pos: dict[str, np.ndarray] = {}
    for _, ann in parsed_anns:
        for o in ann.get("objects", []):
            mk = o.get("model_key")
            if not mk or not o.get("world_pos"):
                continue
            p = np.asarray(o["world_pos"], dtype=np.float64)
            spd = float(o.get("speed_mps", 0.0))
            if mk in prev_pos and spd > 0.15:
                dp = float(np.linalg.norm(p - prev_pos[mk]))
                if 0.005 < dp < 1.5:
                    dt_est = dp / spd
                    if 0.02 <= dt_est <= 1.0:
                        dts.append(dt_est)
            prev_pos[mk] = p
    if len(dts) >= 2:
        return float(np.median(dts)), len(dts)
    return 1.0 / max(default_fps, 0.5), len(dts)


def stage1_canonical_surface_fusion(
    episode_dirs: list[Path],
    voxel_m: float = 0.004,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Stage 1: Normal-Guided Multi-Frame Canonical Surface Fusion across all episodes.
    Returns:
      - canonical_objects[model_key]: dict with pts, nrm, col, coh, obs_frames, obb, stats
      - normal_verifications[episode_name]: empirical world-vs-camera normal verification dict
    """
    bank: dict[str, dict[str, Any]] = {}
    normal_verifications: dict[str, dict[str, Any]] = {}

    for ep_dir in episode_dirs:
        anns = sorted((ep_dir / "annotations").glob("*.json"))
        ep_space = "world"
        verified_done = False

        for ap in anns:
            stem = ap.stem
            ann = json.loads(ap.read_text(encoding="utf-8"))
            dp_p = ep_dir / "depth" / f"{stem}.npy"
            nm_p = ep_dir / "normal" / f"{stem}.npy"
            if not (dp_p.exists() and nm_p.exists()):
                continue

            if not verified_done:
                depth_v = np.load(dp_p).astype(np.float64)
                n_raw_v = np.load(nm_p).astype(np.float64)
                K_v, T_wc_v = camera_matrices_from_ann(ann)
                ver = verify_normal_space(depth_v, n_raw_v, K_v, T_wc_v)
                normal_verifications[ep_dir.name] = ver
                ep_space = ver["space"]
                verified_done = True

            objs = ann.get("objects", [])
            if not objs:
                continue

            depth = np.load(dp_p).astype(np.float64)
            n_raw = np.load(nm_p).astype(np.float64)
            om_p = ep_dir / "object_mask" / f"{stem}.png"
            sk_p = ep_dir / "skin_mask" / f"{stem}.png"
            pm_p = ep_dir / "part_mask" / f"{stem}.png"
            alb_p = ep_dir / "albedo" / f"{stem}.png"
            if not alb_p.exists():
                alb_p = ep_dir / "rgb" / f"{stem}.png"

            om = cv2.imread(str(om_p), cv2.IMREAD_UNCHANGED) if om_p.exists() else None
            sk = cv2.imread(str(sk_p), cv2.IMREAD_UNCHANGED) if sk_p.exists() else None
            pm = cv2.imread(str(pm_p), cv2.IMREAD_UNCHANGED) if pm_p.exists() else None
            rgb = cv2.imread(str(alb_p), cv2.IMREAD_COLOR) if alb_p.exists() else None
            if rgb is not None:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            sk_gray = (sk.mean(axis=2) if sk.ndim == 3 else sk.astype(np.float64)) if sk is not None else None

            K, T_wc = camera_matrices_from_ann(ann)
            R_wc = T_wc[:3, :3]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            H, W = depth.shape

            for o in objs:
                mk = o.get("model_key")
                if not mk or not o.get("world_pos") or not o.get("rot_rad"):
                    continue
                oid = int(o.get("object_id", 0))
                wp = np.asarray(o["world_pos"], dtype=np.float64)
                R_obj = euler_zxy_to_mat(*o["rot_rad"])

                p2 = o.get("pixel_2d")
                c3 = o.get("cam_3d")
                if not p2 or not c3 or float(c3[2]) >= -0.2:
                    continue
                u_c, v_c = float(p2[0]), float(p2[1])
                if not (-200.0 <= u_c <= W + 200.0 and -200.0 <= v_c <= H + 200.0):
                    continue

                rad_px = int(np.clip(0.28 * fx / max(-float(c3[2]), 0.3), 40, 260))
                x1, x2 = max(0, int(u_c - rad_px)), min(W, int(u_c + rad_px))
                y1, y2 = max(0, int(v_c - rad_px)), min(H, int(v_c + rad_px))
                if x2 <= x1 or y2 <= y1:
                    continue

                rd = depth[y1:y2, x1:x2]
                ys, xs = np.where(np.isfinite(rd) & (rd > 0.15) & (rd < 12.0))
                if len(ys) < 15:
                    continue
                gx, gy = xs + x1, ys + y1
                z = rd[ys, xs]
                pc = np.stack([(gx - cx) * z / fx, (gy - cy) * z / fy, z, np.ones_like(z)], axis=1)
                pw = (T_wc @ pc.T).T[:, :3]
                pl = (R_obj.T @ (pw - wp).T).T
                r = np.linalg.norm(pl, axis=1)

                nr_sub = n_raw[gy, gx]
                nr_mag = np.linalg.norm(nr_sub, axis=1)

                # Union of:
                #   (a) Explicit object_mask == oid within 0.25m
                #   (b) G-Buffer non-skin rigid recovery within 0.14m (recovers gripped portions
                #       of smartphones/weapons erased by coarse hand_mask spheres, excluding non-hand body parts)
                cand = np.zeros(len(r), dtype=bool)
                if om is not None and oid > 0:
                    cand |= (om[gy, gx] == oid) & (r <= 0.25)
                if sk_gray is not None:
                    tight = (r <= 0.14) & (sk_gray[gy, gx] < 10.0)
                    if pm is not None:
                        pvals = pm[gy, gx]
                        tight &= (pvals == 0) | (pvals == 5) | (pvals == 8)
                    cand |= tight
                cand &= (nr_mag > 0.5)
                if int(np.count_nonzero(cand)) < 15:
                    continue

                n_world = normals_to_world(nr_sub[cand], ep_space, R_wc)
                n_local = (R_obj.T @ n_world.T).T
                n_local /= np.maximum(np.linalg.norm(n_local, axis=1, keepdims=True), 1e-8)

                cols = rgb[gy[cand], gx[cand]] if rgb is not None else np.full((int(cand.sum()), 3), 180, dtype=np.uint8)
                rec = bank.setdefault(
                    mk,
                    {"pts": [], "nrm": [], "col": [], "fid": [], "frames": 0, "episodes": set()},
                )
                rec["pts"].append(pl[cand])
                rec["nrm"].append(n_local)
                rec["col"].append(cols.astype(np.float64))
                rec["fid"].append(np.full(int(cand.sum()), rec["frames"], dtype=np.int32))
                rec["frames"] += 1
                rec["episodes"].add(ep_dir.name)

    canonical_objects: dict[str, dict[str, Any]] = {}
    for mk, rec in sorted(bank.items()):
        pts = np.concatenate(rec["pts"], axis=0)
        nrm = np.concatenate(rec["nrm"], axis=0)
        col = np.concatenate(rec["col"], axis=0)
        fid = np.concatenate(rec["fid"], axis=0)

        q = np.floor(pts / voxel_m).astype(np.int64)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        qf = np.unique(np.column_stack([inv, fid]), axis=0)
        fcounts = np.bincount(qf[:, 0], minlength=len(counts))

        n_vox = len(counts)
        v_pts = np.zeros((n_vox, 3), dtype=np.float64)
        v_nrm = np.zeros((n_vox, 3), dtype=np.float64)
        v_col = np.zeros((n_vox, 3), dtype=np.float64)
        np.add.at(v_pts, inv, pts)
        np.add.at(v_nrm, inv, nrm)
        np.add.at(v_col, inv, col)

        v_pts /= counts[:, None]
        v_coh = np.linalg.norm(v_nrm, axis=1) / counts
        v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-8)
        v_col = np.clip(v_col / counts[:, None], 0, 255).astype(np.uint8)

        # Multi-frame support + directional normal coherence filter
        min_f = 3 if rec["frames"] >= 20 else 2
        keep = (fcounts >= min_f) & (v_coh >= 0.75)
        if int(keep.sum()) < 150:
            keep = (fcounts >= 2) & (v_coh >= 0.70)
        if int(keep.sum()) < 80:
            keep = (counts >= 2) & (v_coh >= 0.65)
        if int(keep.sum()) < 20:
            keep = np.ones(n_vox, dtype=bool)

        kp, kn, kc, kcoh, kf = v_pts[keep], v_nrm[keep], v_col[keep], v_coh[keep], fcounts[keep]

        # 3D 26-connected-component clustering to isolate primary rigid object core from leaked background
        cids, n_comp = voxel_connected_components(kp, grid_m=0.015)
        if n_comp > 1:
            u_c, c_sz = np.unique(cids, return_counts=True)
            best_c = -1
            best_score = -1.0
            for c, sz in zip(u_c, c_sz):
                if sz < 25:
                    continue
                cp = kp[cids == c]
                d_orig = float(np.linalg.norm(cp, axis=1).min())
                score = float(sz) / (0.04 + d_orig)
                if score > best_score:
                    best_score = score
                    best_c = int(c)
            if best_c >= 0:
                sel = cids == best_c
                kp, kn, kc, kcoh, kf = kp[sel], kn[sel], kc[sel], kcoh[sel], kf[sel]

        obb = compute_pca_obb(kp)
        canonical_objects[mk] = {
            "model_key": mk,
            "pts": kp,
            "nrm": kn,
            "col": kc,
            "coh": kcoh,
            "obs_frames": kf,
            "fused_frames": int(rec["frames"]),
            "raw_points": int(len(pts)),
            "source_episodes": sorted(rec["episodes"]),
            "components_before_filter": int(n_comp),
            "median_normal_coherence": round(float(np.median(kcoh)), 4),
            "mean_normal_coherence": round(float(np.mean(kcoh)), 4),
            "obb": obb,
            # Accumulated cross-episode finger contact heatmap (N_pts, 42)
            "heatmap_by_lm": np.zeros((len(kp), NUM_LANDMARKS_TOTAL), dtype=np.float64),
            "heatmap_frames": 0,
        }

    return canonical_objects, normal_verifications


def stage2_contact_analysis(
    ep_dir: Path,
    canonical_objects: dict[str, dict[str, Any]],
    out_dir: Path,
    sigma_tight_mm: float = 10.0,
    sigma_broad_mm: float = 20.0,
    contact_thresh_mm: float = 15.0,
    near_thresh_mm: float = 40.0,
    tip_ratio: float = 0.60,
    default_fps: float = 5.0,
) -> dict[str, Any]:
    """
    Stage 2: Per-phalanx & per-fingertip fine-grained contact, kinematics, TTC,
    bimanual coordination, grasp taxonomy, and antipodal force-closure analysis for one episode.
    """
    ann_paths = sorted((ep_dir / "annotations").glob("*.json"))
    parsed = [(p.stem, json.loads(p.read_text(encoding="utf-8"))) for p in ann_paths]
    T = len(parsed)
    dt_s, dt_samples = estimate_episode_dt(parsed, default_fps=default_fps)

    # Discover all tracked objects and non-crowd actors
    obj_keys: list[str] = []
    actor_ids_set: set[int] = set()
    for _, a in parsed:
        for act in a.get("actors", []):
            aid = int(act.get("instance_id", 0))
            if 0 < aid < 100:
                actor_ids_set.add(aid)
        for o in a.get("objects", []):
            mk = o.get("model_key")
            if mk and mk not in obj_keys:
                obj_keys.append(mk)
    actor_ids = sorted(actor_ids_set)

    # First pass: determine which (object_key, actor_id) pairs interact closely
    # Always include Protagonist (actor 1) for every object, PLUS any other actor coming within 250mm of object surface
    pair_min_dist: dict[tuple[str, int], float] = {}
    pair_owner: dict[str, int] = {}
    for _, a in parsed:
        actors_map = {int(x["instance_id"]): x for x in a.get("actors", []) if 0 < int(x.get("instance_id", 0)) < 100}
        for o in a.get("objects", []):
            mk = o.get("model_key")
            if mk not in canonical_objects or not o.get("world_pos") or not o.get("rot_rad"):
                continue
            owner = int(o.get("owner_actor_id", 0))
            if owner > 0:
                pair_owner[mk] = owner
            wp = np.asarray(o["world_pos"], dtype=np.float64)
            R_obj = euler_zxy_to_mat(*o["rot_rad"])
            cpts = canonical_objects[mk]["pts"]
            cnrm = canonical_objects[mk]["nrm"]
            for aid, act in actors_map.items():
                lm_w = extract_both_hands_world(act.get("bones", {}), tip_ratio=tip_ratio)
                if not np.any(np.isfinite(lm_w)):
                    continue
                lm_l = (R_obj.T @ (lm_w - wp[None, :]).T).T
                _, d_mm, _ = compute_nearest_surface(lm_l, cpts, cnrm)
                md = float(np.nanmin(d_mm)) if np.any(np.isfinite(d_mm)) else math.inf
                key = (mk, aid)
                if key not in pair_min_dist or md < pair_min_dist[key]:
                    pair_min_dist[key] = md

    active_pairs: list[tuple[str, int]] = []
    primary_actor_for_obj: dict[str, int] = {}
    for mk in obj_keys:
        if mk not in canonical_objects:
            continue
        cands = [(aid, pair_min_dist.get((mk, aid), math.inf)) for aid in actor_ids]
        cands.sort(key=lambda x: x[1])
        # Primary actor: explicit owner if > 0 else closest actor
        prim = pair_owner.get(mk, cands[0][0] if cands else 1)
        primary_actor_for_obj[mk] = prim
        for aid, md in cands:
            if aid == prim or aid == 1 or md < 250.0:
                if (mk, aid) not in active_pairs:
                    active_pairs.append((mk, aid))

    P = len(active_pairs)
    pair_labels = [f"{mk}__actor{aid}" for mk, aid in active_pairs]

    # Allocate dense arrays (T, P, ...)
    frame_ids = [stem for stem, _ in parsed]
    actions = [str(a.get("action", "")) for _, a in parsed]
    obj_present = np.zeros((T, P), dtype=np.bool_)
    lm_local_all = np.full((T, P, NUM_LANDMARKS_TOTAL, 3), np.nan, dtype=np.float32)
    dist_mm_all = np.full((T, P, NUM_LANDMARKS_TOTAL), np.nan, dtype=np.float32)
    signed_mm_all = np.full((T, P, NUM_LANDMARKS_TOTAL), np.nan, dtype=np.float32)
    prob_10_all = np.full((T, P, NUM_LANDMARKS_TOTAL), np.nan, dtype=np.float32)
    prob_20_all = np.full((T, P, NUM_LANDMARKS_TOTAL), np.nan, dtype=np.float32)
    nn_idx_all = np.full((T, P, NUM_LANDMARKS_TOTAL), -1, dtype=np.int32)
    # Contact zone codes: 0=free, 1=near_contact(15..40mm), 2=surface_contact([0,15mm]), 3=penetration(sd<0 & d<=25mm)
    zone_all = np.zeros((T, P, NUM_LANDMARKS_TOTAL), dtype=np.int8)

    # Kinematics & coordination arrays
    hand_center_w = np.full((T, P, 2, 3), np.nan, dtype=np.float64)
    obj_pos_w = np.full((T, P, 3), np.nan, dtype=np.float64)
    min_dist_L_mm = np.full((T, P), np.nan, dtype=np.float32)
    min_dist_R_mm = np.full((T, P), np.nan, dtype=np.float32)
    lr_wrist_mm = np.full((T, P), np.nan, dtype=np.float32)
    lr_tip_mm = np.full((T, P), np.nan, dtype=np.float32)

    rel_speed_L = np.full((T, P), np.nan, dtype=np.float32)
    rel_speed_R = np.full((T, P), np.nan, dtype=np.float32)
    approach_L = np.full((T, P), np.nan, dtype=np.float32)
    approach_R = np.full((T, P), np.nan, dtype=np.float32)
    ttc_L = np.full((T, P), np.nan, dtype=np.float32)
    ttc_R = np.full((T, P), np.nan, dtype=np.float32)

    antipodal_raw_arr = np.zeros((T, P), dtype=np.float32)
    antipodal_eff_arr = np.zeros((T, P), dtype=np.float32)
    antipodal_w_arr = np.zeros((T, P), dtype=np.float32)
    grasp_tax_arr = np.full((T, P), "no_object", dtype=object)
    bimanual_role_arr = np.full((T, P), "no_object", dtype=object)

    # Also track Protagonist L-R inter-hand distance across ALL T frames (even when objects absent, e.g. ep01 f04..f41)
    protag_lr_wrist_mm = np.full(T, np.nan, dtype=np.float32)

    # Per-episode object heatmaps
    ep_heatmaps: dict[str, np.ndarray] = {
        mk: np.zeros((len(canonical_objects[mk]["pts"]), NUM_LANDMARKS_TOTAL), dtype=np.float64)
        for mk in obj_keys
        if mk in canonical_objects
    }

    # Pass 1: Geometry, distances, signed distances, probabilities, heatmaps, antipodal scores
    owner_flags = np.zeros((T, P), dtype=np.int32)
    for ti, (stem, a) in enumerate(parsed):
        actors_map = {int(x["instance_id"]): x for x in a.get("actors", []) if 0 < int(x.get("instance_id", 0)) < 100}
        objs_map = {o.get("model_key"): o for o in a.get("objects", []) if o.get("model_key")}

        if 1 in actors_map:
            bm1 = actors_map[1].get("bones", {})
            lh = bm1.get("SKEL_L_HAND", {}).get("world")
            rh = bm1.get("SKEL_R_HAND", {}).get("world")
            if lh is not None and rh is not None:
                protag_lr_wrist_mm[ti] = float(np.linalg.norm(np.asarray(lh) - np.asarray(rh)) * 1000.0)

        for pi, (mk, aid) in enumerate(active_pairs):
            o = objs_map.get(mk)
            act = actors_map.get(aid)
            if o is None or act is None or not o.get("world_pos") or not o.get("rot_rad"):
                continue

            lm_w = extract_both_hands_world(act.get("bones", {}), tip_ratio=tip_ratio)
            if not np.any(np.isfinite(lm_w)):
                continue

            wp = np.asarray(o["world_pos"], dtype=np.float64)
            R_obj = euler_zxy_to_mat(*o["rot_rad"])
            cobj = canonical_objects[mk]
            cpts, cnrm = cobj["pts"], cobj["nrm"]

            lm_l = (R_obj.T @ (lm_w - wp[None, :]).T).T
            nn_idx, d_mm, sd_mm = compute_nearest_surface(lm_l, cpts, cnrm)
            p10 = np.exp(-0.5 * (d_mm / sigma_tight_mm) ** 2)
            p20 = np.exp(-0.5 * (d_mm / sigma_broad_mm) ** 2)

            zones = np.zeros(NUM_LANDMARKS_TOTAL, dtype=np.int8)
            valid_d = np.isfinite(d_mm)
            zones[valid_d & (d_mm <= near_thresh_mm)] = 1
            zones[valid_d & (d_mm <= contact_thresh_mm) & (sd_mm >= 0.0)] = 2
            zones[valid_d & (d_mm <= 25.0) & (sd_mm < 0.0)] = 3

            obj_present[ti, pi] = True
            owner_flags[ti, pi] = int(o.get("owner_actor_id", 0))
            lm_local_all[ti, pi] = lm_l.astype(np.float32)
            dist_mm_all[ti, pi] = d_mm.astype(np.float32)
            signed_mm_all[ti, pi] = sd_mm.astype(np.float32)
            prob_10_all[ti, pi] = p10.astype(np.float32)
            prob_20_all[ti, pi] = p20.astype(np.float32)
            nn_idx_all[ti, pi] = nn_idx
            zone_all[ti, pi] = zones

            obj_pos_w[ti, pi] = wp
            lmL_w = lm_w[:NUM_LANDMARKS_PER_HAND]
            lmR_w = lm_w[NUM_LANDMARKS_PER_HAND:]
            if np.all(np.isfinite(lmL_w)):
                hand_center_w[ti, pi, 0] = np.mean(lmL_w, axis=0)
            if np.all(np.isfinite(lmR_w)):
                hand_center_w[ti, pi, 1] = np.mean(lmR_w, axis=0)

            dL = d_mm[:NUM_LANDMARKS_PER_HAND]
            dR = d_mm[NUM_LANDMARKS_PER_HAND:]
            if np.any(np.isfinite(dL)):
                min_dist_L_mm[ti, pi] = float(np.nanmin(dL))
            if np.any(np.isfinite(dR)):
                min_dist_R_mm[ti, pi] = float(np.nanmin(dR))

            if np.all(np.isfinite(lm_w[0])) and np.all(np.isfinite(lm_w[NUM_LANDMARKS_PER_HAND])):
                lr_wrist_mm[ti, pi] = float(np.linalg.norm(lm_w[0] - lm_w[NUM_LANDMARKS_PER_HAND]) * 1000.0)
            # Min inter-fingertip distance across L tips [4,8,12,16,20] and R tips [25,29,33,37,41]
            l_tips = lm_w[[4, 8, 12, 16, 20]]
            r_tips = lm_w[[25, 29, 33, 37, 41]]
            if np.all(np.isfinite(l_tips)) and np.all(np.isfinite(r_tips)):
                tip_d = np.linalg.norm(l_tips[:, None, :] - r_tips[None, :, :], axis=-1)
                lr_tip_mm[ti, pi] = float(np.min(tip_d) * 1000.0)

            raw_a, eff_a, w_a = compute_antipodal_scores(
                lm_l, nn_idx, d_mm, sd_mm, cnrm,
                near_thresh_mm=near_thresh_mm, sigma_broad_mm=sigma_broad_mm,
            )
            antipodal_raw_arr[ti, pi] = raw_a
            antipodal_eff_arr[ti, pi] = eff_a
            antipodal_w_arr[ti, pi] = w_a

            # Accumulate per-object-point finger contact heatmap for primary interacting actor
            if aid == primary_actor_for_obj.get(mk) and np.nanmin(d_mm) <= 65.0:
                sigma_m = sigma_broad_mm / 1000.0
                inv_2s2 = 1.0 / (2.0 * sigma_m * sigma_m)
                # Only landmarks within 80mm contribute meaningfully
                close_lm = np.where(np.isfinite(d_mm) & (d_mm <= 80.0))[0]
                if len(close_lm) > 0:
                    diff = cpts[:, None, :] - lm_l[close_lm][None, :, :]  # (N, K, 3)
                    d2 = np.sum(diff * diff, axis=-1)
                    contrib = np.exp(-d2 * inv_2s2)
                    ep_heatmaps[mk][:, close_lm] += contrib
                    cobj["heatmap_by_lm"][:, close_lm] += contrib
                    cobj["heatmap_frames"] += 1

    # Pass 2: Pre-contact kinematics (relative velocity, approach speed, TTC) & taxonomy/roles
    for pi, (mk, aid) in enumerate(active_pairs):
        for side_idx, (min_d_arr, rspd_arr, app_arr, ttc_arr) in enumerate(
            [
                (min_dist_L_mm[:, pi], rel_speed_L[:, pi], approach_L[:, pi], ttc_L[:, pi]),
                (min_dist_R_mm[:, pi], rel_speed_R[:, pi], approach_R[:, pi], ttc_R[:, pi]),
            ]
        ):
            rel_pos = hand_center_w[:, pi, side_idx, :] - obj_pos_w[:, pi, :]  # (T, 3)
            for ti in range(T):
                if not obj_present[ti, pi] or not np.all(np.isfinite(rel_pos[ti])):
                    continue
                # Pick valid neighbors avoiding teleport jumps (>1.5m world jump)
                has_prev = (
                    ti > 0
                    and obj_present[ti - 1, pi]
                    and np.all(np.isfinite(rel_pos[ti - 1]))
                    and float(np.linalg.norm(obj_pos_w[ti, pi] - obj_pos_w[ti - 1, pi])) < 1.5
                )
                has_next = (
                    ti + 1 < T
                    and obj_present[ti + 1, pi]
                    and np.all(np.isfinite(rel_pos[ti + 1]))
                    and float(np.linalg.norm(obj_pos_w[ti + 1, pi] - obj_pos_w[ti, pi])) < 1.5
                )
                if has_prev and has_next:
                    v_rel = (rel_pos[ti + 1] - rel_pos[ti - 1]) / (2.0 * dt_s)
                    app = -(float(min_d_arr[ti + 1]) - float(min_d_arr[ti - 1])) / (2.0 * dt_s * 1000.0)
                elif has_prev:
                    v_rel = (rel_pos[ti] - rel_pos[ti - 1]) / dt_s
                    app = -(float(min_d_arr[ti]) - float(min_d_arr[ti - 1])) / (dt_s * 1000.0)
                elif has_next:
                    v_rel = (rel_pos[ti + 1] - rel_pos[ti]) / dt_s
                    app = -(float(min_d_arr[ti + 1]) - float(min_d_arr[ti])) / (dt_s * 1000.0)
                else:
                    v_rel = np.zeros(3)
                    app = 0.0

                rspd_arr[ti] = float(np.linalg.norm(v_rel))
                app_arr[ti] = float(app)

                d_curr = float(min_d_arr[ti])
                if d_curr <= contact_thresh_mm:
                    ttc_arr[ti] = 0.0
                elif app > 0.02:
                    ttc_arr[ti] = float(np.clip((d_curr / 1000.0 - contact_thresh_mm / 1000.0) / app, 0.0, 10.0))
                else:
                    ttc_arr[ti] = np.nan

        obj_thick_mm = float(canonical_objects[mk]["obb"]["local_thickness_mm"])
        for ti in range(T):
            if not obj_present[ti, pi]:
                continue
            tL = float(ttc_L[ti, pi])
            tR = float(ttc_R[ti, pi])
            t_min = min(tL if math.isfinite(tL) else math.inf, tR if math.isfinite(tR) else math.inf)
            grasp_tax_arr[ti, pi] = classify_grasp_taxonomy(
                dist_mm_all[ti, pi],
                signed_mm_all[ti, pi],
                float(antipodal_eff_arr[ti, pi]),
                float(lr_wrist_mm[ti, pi]),
                t_min,
                actions[ti],
                int(owner_flags[ti, pi]),
                aid,
                obj_thick_mm,
                near_thresh_mm=near_thresh_mm,
            )
            bimanual_role_arr[ti, pi] = classify_bimanual_role(
                float(min_dist_L_mm[ti, pi]),
                float(min_dist_R_mm[ti, pi]),
                float(rel_speed_L[ti, pi]),
                float(rel_speed_R[ti, pi]),
                tL,
                tR,
                near_thresh_mm=near_thresh_mm,
            )

    # Save per-episode NPZ
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{ep_dir.name}_contact_hoi.npz"
    npz_payload: dict[str, Any] = {
        "episode": ep_dir.name,
        "dt_s": np.float32(dt_s),
        "frame_ids": np.asarray(frame_ids),
        "actions": np.asarray(actions),
        "landmark_names": np.asarray(LANDMARK_NAMES),
        "pair_labels": np.asarray(pair_labels),
        "pair_object_keys": np.asarray([mk for mk, _ in active_pairs]),
        "pair_actor_ids": np.asarray([aid for _, aid in active_pairs], dtype=np.int32),
        "obj_present": obj_present,
        "lm_local_m": lm_local_all,
        "dist_mm": dist_mm_all,
        "signed_dist_mm": signed_mm_all,
        "prob_10mm": prob_10_all,
        "prob_20mm": prob_20_all,
        "nn_surface_idx": nn_idx_all,
        "contact_zone": zone_all,
        "min_dist_L_mm": min_dist_L_mm,
        "min_dist_R_mm": min_dist_R_mm,
        "lr_wrist_dist_mm": lr_wrist_mm,
        "lr_tip_dist_mm": lr_tip_mm,
        "protag_lr_wrist_dist_mm": protag_lr_wrist_mm,
        "rel_speed_L_mps": rel_speed_L,
        "rel_speed_R_mps": rel_speed_R,
        "approach_speed_L_mps": approach_L,
        "approach_speed_R_mps": approach_R,
        "ttc_L_s": ttc_L,
        "ttc_R_s": ttc_R,
        "antipodal_raw": antipodal_raw_arr,
        "antipodal_effective": antipodal_eff_arr,
        "antipodal_weighted": antipodal_w_arr,
        "grasp_taxonomy": grasp_tax_arr.astype(str),
        "bimanual_role": bimanual_role_arr.astype(str),
    }
    for mk, hm in ep_heatmaps.items():
        tot = hm.sum(axis=1)
        dom = np.argmax(hm, axis=1).astype(np.int32)
        dom[tot < 1e-4] = -1
        npz_payload[f"heatmap_{mk}_total"] = tot.astype(np.float32)
        npz_payload[f"heatmap_{mk}_dominant_lm"] = dom

    np.savez_compressed(npz_path, **npz_payload)

    # Build human-readable per-episode timeline JSON
    def _clean(v: float, nd: int = 2) -> float | None:
        return round(float(v), nd) if math.isfinite(float(v)) else None

    pair_summaries = []
    timeline_rows = []
    for pi, (mk, aid) in enumerate(active_pairs):
        pres_idx = np.where(obj_present[:, pi])[0]
        if len(pres_idx) == 0:
            continue
        dL_p = min_dist_L_mm[pres_idx, pi]
        dR_p = min_dist_R_mm[pres_idx, pi]
        d_both_min = np.minimum(dL_p, dR_p)
        n_c15 = int(np.sum(d_both_min <= contact_thresh_mm))
        n_c40 = int(np.sum(d_both_min <= near_thresh_mm))
        n_pen_frames = int(np.sum(np.any(zone_all[pres_idx, pi] == 3, axis=1)))
        n_bim_frames = int(np.sum((dL_p <= near_thresh_mm) & (dR_p <= near_thresh_mm)))

        tax_hist: dict[str, int] = {}
        role_hist: dict[str, int] = {}
        for ti in pres_idx:
            t_lbl = str(grasp_tax_arr[ti, pi])
            r_lbl = str(bimanual_role_arr[ti, pi])
            tax_hist[t_lbl] = tax_hist.get(t_lbl, 0) + 1
            role_hist[r_lbl] = role_hist.get(r_lbl, 0) + 1

        # Positive finite pre-contact TTCs (> 0)
        ttc_pos = np.concatenate([ttc_L[pres_idx, pi], ttc_R[pres_idx, pi]])
        ttc_pos = ttc_pos[np.isfinite(ttc_pos) & (ttc_pos > 1e-4)]

        # Best contacting frame
        best_ti = int(pres_idx[int(np.argmin(d_both_min))])
        best_d = dist_mm_all[best_ti, pi]
        best_sd = signed_mm_all[best_ti, pi]
        top5_idx = np.argsort(best_d)[:5]
        top5_lms = [
            {
                "landmark": LANDMARK_NAMES[int(k)],
                "dist_mm": round(float(best_d[k]), 2),
                "signed_dist_mm": round(float(best_sd[k]), 2),
                "prob_10mm": round(float(prob_10_all[best_ti, pi, k]), 3),
                "prob_20mm": round(float(prob_20_all[best_ti, pi, k]), 3),
            }
            for k in top5_idx
            if np.isfinite(best_d[k])
        ]

        pair_summaries.append(
            {
                "pair_label": pair_labels[pi],
                "model_key": mk,
                "actor_id": int(aid),
                "is_primary_actor": bool(aid == primary_actor_for_obj.get(mk)),
                "frames_present": int(len(pres_idx)),
                "frames_contact_15mm": n_c15,
                "frames_near_contact_40mm": n_c40,
                "frames_with_penetration": n_pen_frames,
                "frames_bimanual_contact_40mm": n_bim_frames,
                "min_dist_overall_mm": _clean(float(np.nanmin(d_both_min)), 2),
                "min_dist_L_mm": _clean(float(np.nanmin(dL_p)), 2),
                "min_dist_R_mm": _clean(float(np.nanmin(dR_p)), 2),
                "median_dist_L_mm": _clean(float(np.nanmedian(dL_p)), 2),
                "median_dist_R_mm": _clean(float(np.nanmedian(dR_p)), 2),
                "max_antipodal_raw": round(float(np.max(antipodal_raw_arr[pres_idx, pi])), 4),
                "max_antipodal_effective": round(float(np.max(antipodal_eff_arr[pres_idx, pi])), 4),
                "mean_antipodal_effective_when_contact": _clean(
                    float(np.mean(antipodal_eff_arr[pres_idx, pi][d_both_min <= near_thresh_mm]))
                    if n_c40 > 0
                    else math.nan,
                    4,
                ),
                "max_rel_speed_mps": _clean(
                    float(np.nanmax(np.concatenate([rel_speed_L[pres_idx, pi], rel_speed_R[pres_idx, pi]]))), 3
                ),
                "pre_contact_ttc_count": int(len(ttc_pos)),
                "pre_contact_ttc_min_s": _clean(float(np.min(ttc_pos)) if len(ttc_pos) else math.nan, 3),
                "pre_contact_ttc_median_s": _clean(float(np.median(ttc_pos)) if len(ttc_pos) else math.nan, 3),
                "grasp_taxonomy_counts": tax_hist,
                "bimanual_role_counts": role_hist,
                "peak_contact_frame": frame_ids[best_ti],
                "peak_contact_top5_landmarks": top5_lms,
            }
        )

    for ti in range(T):
        frame_pairs = []
        for pi, (mk, aid) in enumerate(active_pairs):
            if not obj_present[ti, pi]:
                continue
            d_all = dist_mm_all[ti, pi]
            sd_all = signed_mm_all[ti, pi]
            # Per-finger min distance (5 L + 5 R)
            finger_min_L = {
                FINGER_NAMES[f]: _clean(float(np.nanmin(d_all[1 + 4 * f : 1 + 4 * (f + 1)])), 2)
                for f in range(5)
            }
            finger_min_R = {
                FINGER_NAMES[f]: _clean(
                    float(np.nanmin(d_all[NUM_LANDMARKS_PER_HAND + 1 + 4 * f : NUM_LANDMARKS_PER_HAND + 1 + 4 * (f + 1)])),
                    2,
                )
                for f in range(5)
            }
            z_row = zone_all[ti, pi]
            frame_pairs.append(
                {
                    "model_key": mk,
                    "actor_id": int(aid),
                    "min_dist_L_mm": _clean(float(min_dist_L_mm[ti, pi]), 2),
                    "min_dist_R_mm": _clean(float(min_dist_R_mm[ti, pi]), 2),
                    "finger_min_L_mm": finger_min_L,
                    "finger_min_R_mm": finger_min_R,
                    "n_landmarks_contact_15mm": int(np.sum(np.isfinite(d_all) & (d_all <= contact_thresh_mm))),
                    "n_landmarks_near_40mm": int(np.sum(np.isfinite(d_all) & (d_all <= near_thresh_mm))),
                    "n_landmarks_penetration": int(np.sum(z_row == 3)),
                    "mean_prob_10mm_top5": _clean(float(np.mean(np.sort(prob_10_all[ti, pi])[-5:])), 3),
                    "mean_prob_20mm_top5": _clean(float(np.mean(np.sort(prob_20_all[ti, pi])[-5:])), 3),
                    "rel_speed_L_mps": _clean(float(rel_speed_L[ti, pi]), 3),
                    "rel_speed_R_mps": _clean(float(rel_speed_R[ti, pi]), 3),
                    "approach_speed_L_mps": _clean(float(approach_L[ti, pi]), 3),
                    "approach_speed_R_mps": _clean(float(approach_R[ti, pi]), 3),
                    "ttc_L_s": _clean(float(ttc_L[ti, pi]), 3),
                    "ttc_R_s": _clean(float(ttc_R[ti, pi]), 3),
                    "lr_wrist_dist_mm": _clean(float(lr_wrist_mm[ti, pi]), 1),
                    "lr_tip_dist_mm": _clean(float(lr_tip_mm[ti, pi]), 1),
                    "antipodal_raw": round(float(antipodal_raw_arr[ti, pi]), 4),
                    "antipodal_effective": round(float(antipodal_eff_arr[ti, pi]), 4),
                    "antipodal_weighted": round(float(antipodal_w_arr[ti, pi]), 4),
                    "grasp_taxonomy": str(grasp_tax_arr[ti, pi]),
                    "bimanual_role": str(bimanual_role_arr[ti, pi]),
                    "min_signed_dist_mm": _clean(float(np.nanmin(sd_all)), 2),
                }
            )
        timeline_rows.append(
            {
                "frame_idx": ti,
                "frame_id": frame_ids[ti],
                "time_s": round(ti * dt_s, 3),
                "action": actions[ti],
                "protag_lr_wrist_dist_mm": _clean(float(protag_lr_wrist_mm[ti]), 1),
                "interactions": frame_pairs,
            }
        )

    tl_path = out_dir / f"{ep_dir.name}_contact_timeline.json"
    tl_doc = {
        "schema": "leonida4d_fine_contact_timeline_v1",
        "episode": ep_dir.name,
        "total_frames": T,
        "effective_dt_s": round(dt_s, 4),
        "effective_fps": round(1.0 / dt_s, 2),
        "dt_calibration_samples": dt_samples,
        "contact_thresholds_mm": {
            "surface_contact_mm": contact_thresh_mm,
            "near_contact_mm": near_thresh_mm,
            "sigma_tight_mm": sigma_tight_mm,
            "sigma_broad_mm": sigma_broad_mm,
        },
        "pair_summaries": pair_summaries,
        "frames": timeline_rows,
    }
    tl_path.write_text(json.dumps(tl_doc, indent=2), encoding="utf-8")

    return {
        "episode": ep_dir.name,
        "total_frames": T,
        "effective_dt_s": round(dt_s, 4),
        "effective_fps": round(1.0 / dt_s, 2),
        "npz_file": npz_path.name,
        "timeline_json": tl_path.name,
        "pair_summaries": pair_summaries,
        "_npz_data": npz_payload,  # kept in memory for diagnostic plotting
    }


# ---------------------------------------------------------------------------
# High-Resolution Scientific Diagnostic Plotting (Pure NumPy + OpenCV + PIL)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if mono:
        candidates = ["consolab.ttf" if bold else "consola.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf"]
    elif bold:
        candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"]
    else:
        candidates = ["segoeui.ttf", "arial.ttf", "calibri.ttf", "DejaVuSans.ttf"]
    search_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts")]
    for d in search_dirs:
        if not d.exists():
            continue
        for fname in candidates:
            p = d / fname
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _render_3d_object_panel(
    w: int,
    h: int,
    cobj: dict[str, Any],
    title: str,
    subtitle: str,
    yaw_deg: float = 38.0,
    pitch_deg: float = -22.0,
    overlay_lm_local: np.ndarray | None = None,
    overlay_dist_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Render crisp 3D isometric projection of canonical oriented object + heatmap + OBB + normals + contacting fingers."""
    img = np.full((h, w, 3), [17, 21, 29], dtype=np.uint8)
    pts = cobj["pts"]
    nrm = cobj["nrm"]
    hm_total = cobj["heatmap_by_lm"].sum(axis=1)
    hm_max = float(np.max(hm_total)) if len(hm_total) else 0.0
    hm_norm = hm_total / max(hm_max, 1e-6) if hm_max > 1e-4 else np.zeros(len(pts))
    cols = heatmap_rgb(hm_norm, cobj["col"].astype(np.float64))

    obb = cobj["obb"]
    center = np.asarray(obb["center_local_m"], dtype=np.float64)
    corners = np.asarray(obb["corners_local_m"], dtype=np.float64)

    # Compute viewing rotation
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    R_view = Rx @ Rz

    # Fit scale cleanly to panel canvas (including OBB and close fingers)
    all_fit = [pts - center[None, :], corners - center[None, :]]
    if overlay_lm_local is not None and overlay_dist_mm is not None:
        close_ov = np.all(np.isfinite(overlay_lm_local), axis=1) & (overlay_dist_mm <= 60.0)
        if np.any(close_ov):
            all_fit.append(overlay_lm_local[close_ov] - center[None, :])
    fit_pts = np.concatenate(all_fit, axis=0) @ R_view.T
    span_x = max(float(fit_pts[:, 0].max() - fit_pts[:, 0].min()), 0.04)
    span_z = max(float(fit_pts[:, 2].max() - fit_pts[:, 2].min()), 0.04)
    scale = min((w - 130) / span_x, (h - 165) / span_z) * 0.88
    cx_p = w * 0.48
    cy_p = h * 0.56
    mid_x = 0.5 * (fit_pts[:, 0].max() + fit_pts[:, 0].min())
    mid_z = 0.5 * (fit_pts[:, 2].max() + fit_pts[:, 2].min())

    def proj(p3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pr = (p3 - center[None, :]) @ R_view.T
        u = (pr[:, 0] - mid_x) * scale + cx_p
        v = -(pr[:, 2] - mid_z) * scale + cy_p
        depth = pr[:, 1]
        return u, v, depth

    # 1. Draw OBB wireframe edges (back)
    obb_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    cu, cv_p, _ = proj(corners)
    for a, b in obb_edges:
        cv2.line(
            img,
            (int(round(cu[a])), int(round(cv_p[a]))),
            (int(round(cu[b])), int(round(cv_p[b]))),
            (78, 102, 132),
            1,
            cv2.LINE_AA,
        )

    # 2. Splat depth-sorted canonical oriented points with heatmap colors
    pu, pv, pdepth = proj(pts)
    order = np.argsort(pdepth)  # back-to-front
    pt_rad = 3 if len(pts) < 2500 else 2
    for idx in order:
        ui, vi = int(round(pu[idx])), int(round(pv[idx]))
        if 10 <= ui < w - 10 and 68 <= vi < h - 38:
            c = cols[idx]
            cv2.circle(img, (ui, vi), pt_rad, (int(c[2]), int(c[1]), int(c[0])), -1, cv2.LINE_AA)

    # 3. Draw sparse canonical surface normal quivers (~45 points) to prove verified outward orientation
    step = max(len(pts) // 45, 1)
    n_idx = np.arange(0, len(pts), step)
    n_len = max(float(obb["extents_m"][0]) * 0.14, 0.015)
    p_start = pts[n_idx]
    p_end = p_start + nrm[n_idx] * n_len
    su, sv, _ = proj(p_start)
    eu, ev, _ = proj(p_end)
    for k in range(len(n_idx)):
        p1 = (int(round(su[k])), int(round(sv[k])))
        p2 = (int(round(eu[k])), int(round(ev[k])))
        if 10 <= p1[0] < w - 10 and 68 <= p1[1] < h - 38:
            cv2.arrowedLine(img, p1, p2, (190, 235, 255), 1, cv2.LINE_AA, tipLength=0.28)

    # 4. Overlay contacting finger bones & tips on peak contact frame
    if overlay_lm_local is not None and overlay_dist_mm is not None:
        for side_idx, (col_bgr, tag) in enumerate([((255, 210, 60), "L"), ((115, 110, 255), "R")]):
            off = side_idx * NUM_LANDMARKS_PER_HAND
            hand_lm = overlay_lm_local[off : off + NUM_LANDMARKS_PER_HAND]
            hand_d = overlay_dist_mm[off : off + NUM_LANDMARKS_PER_HAND]
            if not np.any(np.isfinite(hand_d)) or float(np.nanmin(hand_d)) > 45.0:
                continue
            hu, hv, _ = proj(hand_lm)
            for f in range(5):
                chain = [1 + 4 * f, 2 + 4 * f, 3 + 4 * f, 4 + 4 * f]
                for a, b in zip(chain[:-1], chain[1:]):
                    if hand_d[a] <= 75.0 or hand_d[b] <= 75.0:
                        cv2.line(
                            img,
                            (int(round(hu[a])), int(round(hv[a]))),
                            (int(round(hu[b])), int(round(hv[b]))),
                            col_bgr,
                            2,
                            cv2.LINE_AA,
                        )
            for j in range(1, NUM_LANDMARKS_PER_HAND):
                if np.isfinite(hand_d[j]) and hand_d[j] <= 45.0:
                    ui, vi = int(round(hu[j])), int(round(hv[j]))
                    if 10 <= ui < w - 10 and 68 <= vi < h - 38:
                        rad = 5 if hand_d[j] <= 15.0 else 4
                        fill = (60, 255, 140) if hand_d[j] <= 15.0 else col_bgr
                        cv2.circle(img, (ui, vi), rad, (15, 15, 20), -1, cv2.LINE_AA)
                        cv2.circle(img, (ui, vi), rad - 1, fill, -1, cv2.LINE_AA)

    # 5. Colorbar legend on right edge
    cb_x1, cb_x2 = w - 42, w - 26
    cb_y1, cb_y2 = 95, h - 75
    for y in range(cb_y1, cb_y2):
        frac = 1.0 - (y - cb_y1) / max(cb_y2 - cb_y1 - 1, 1)
        c = heatmap_rgb(np.array([frac]))[0]
        img[y, cb_x1:cb_x2] = (int(c[2]), int(c[1]), int(c[0]))
    cv2.rectangle(img, (cb_x1, cb_y1), (cb_x2, cb_y2), (140, 155, 175), 1)

    # 6. Crisp PIL typography overlay
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb_img)
    draw = ImageDraw.Draw(pil)
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(14, bold=False)
    f_mono = _load_font(13, mono=True)

    draw.rectangle([0, 0, w, 64], fill=(24, 30, 42))
    draw.line([(0, 64), (w, 64)], fill=(56, 70, 92), width=1)
    draw.text((16, 10), title, fill=(242, 247, 255), font=f_title)
    draw.text((16, 37), subtitle, fill=(165, 195, 225), font=f_sub)

    draw.text((cb_x1 - 12, cb_y1 - 18), "Hot", fill=(255, 210, 110), font=f_mono)
    draw.text((cb_x1 - 14, cb_y2 + 4), "0.0", fill=(150, 170, 195), font=f_mono)

    ext_mm = obb["extents_mm"]
    footer = (
        f"PCA OBB: {ext_mm[0]:.1f}x{ext_mm[1]:.1f}x{ext_mm[2]:.1f} mm "
        f"({obb['obb_volume_cm3']:.0f} cm3, {obb['volume_reduction_vs_coarse_x']:.0f}x tighter) | "
        f"coh={cobj['median_normal_coherence']:.4f} | N={len(pts)}"
    )
    draw.rectangle([0, h - 32, w, h], fill=(22, 27, 38))
    draw.text((14, h - 24), footer, fill=(195, 218, 240), font=f_mono)
    draw.rectangle([0, 0, w - 1, h - 1], outline=(60, 74, 96), width=2)
    return np.asarray(pil)


def _render_curve_panel(
    w: int,
    h: int,
    title: str,
    subtitle: str,
    x_vals: np.ndarray,
    x_label: str,
    y_label: str,
    y_max: float,
    series: list[tuple[str, np.ndarray, tuple[int, int, int], int]],
    phase_labels: list[str] | None = None,
    sec_series: tuple[str, np.ndarray, tuple[int, int, int], float] | None = None,
    hlines: list[tuple[float, str, tuple[int, int, int]]] | None = None,
) -> np.ndarray:
    """Render an ultra-crisp anti-aliased multi-series scientific chart with phase ribbon & optional right Y-axis."""
    img = np.full((h, w, 3), [17, 21, 29], dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 76, 72 if sec_series else 32, 100, 82
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    # Plot background & grid
    cv2.rectangle(img, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (23, 28, 39), -1)
    n_yt = 5
    for k in range(n_yt + 1):
        gy = int(round(pad_t + plot_h * (1.0 - k / n_yt)))
        cv2.line(img, (pad_l, gy), (pad_l + plot_w, gy), (42, 50, 66), 1)

    x_min = float(np.min(x_vals))
    x_max = max(float(np.max(x_vals)), x_min + 1.0)

    def map_x(xv: float) -> int:
        return int(round(pad_l + (xv - x_min) / (x_max - x_min) * plot_w))

    def map_y(yv: float, ymax_v: float = y_max) -> int:
        clamped = float(np.clip(yv, 0.0, ymax_v))
        return int(round(pad_t + plot_h * (1.0 - clamped / ymax_v)))

    # Reference threshold lines (15mm contact, 40mm near-contact)
    if hlines:
        for yv, _, col_rgb in hlines:
            if 0 <= yv <= y_max:
                gy = map_y(yv)
                bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
                for x0 in range(pad_l, pad_l + plot_w, 12):
                    cv2.line(img, (x0, gy), (min(x0 + 6, pad_l + plot_w), gy), bgr, 1)

    # Secondary axis series (e.g. TTC or Antipodal score)
    if sec_series is not None:
        _, svals, scol_rgb, smax = sec_series
        sbgr = (scol_rgb[2], scol_rgb[1], scol_rgb[0])
        pts_s = []
        for xv, yv in zip(x_vals, svals):
            if np.isfinite(yv):
                pts_s.append((map_x(float(xv)), map_y(float(yv), smax)))
            else:
                if len(pts_s) >= 2:
                    cv2.polylines(img, [np.array(pts_s, dtype=np.int32)], False, sbgr, 2, cv2.LINE_AA)
                elif len(pts_s) == 1:
                    cv2.circle(img, pts_s[0], 4, sbgr, -1, cv2.LINE_AA)
                pts_s = []
        if len(pts_s) >= 2:
            cv2.polylines(img, [np.array(pts_s, dtype=np.int32)], False, sbgr, 2, cv2.LINE_AA)
        for xv, yv in zip(x_vals, svals):
            if np.isfinite(yv):
                cv2.circle(img, (map_x(float(xv)), map_y(float(yv), smax)), 4, sbgr, -1, cv2.LINE_AA)

    # Primary series
    for _, yvals, col_rgb, lw in series:
        bgr = (col_rgb[2], col_rgb[1], col_rgb[0])
        seg = []
        for xv, yv in zip(x_vals, yvals):
            if np.isfinite(yv):
                seg.append((map_x(float(xv)), map_y(float(yv))))
            else:
                if len(seg) >= 2:
                    cv2.polylines(img, [np.array(seg, dtype=np.int32)], False, bgr, lw, cv2.LINE_AA)
                seg = []
        if len(seg) >= 2:
            cv2.polylines(img, [np.array(seg, dtype=np.int32)], False, bgr, lw, cv2.LINE_AA)
        for xv, yv in zip(x_vals, yvals):
            if np.isfinite(yv):
                cv2.circle(img, (map_x(float(xv)), map_y(float(yv))), max(lw + 1, 3), bgr, -1, cv2.LINE_AA)

    # Border around plot
    cv2.rectangle(img, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (92, 110, 138), 1)

    # Convert to PIL for crisp labels, legends, and phase ribbon
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    f_title = _load_font(19, bold=True)
    f_sub = _load_font(13, bold=False)
    f_tick = _load_font(12, mono=True)
    f_leg = _load_font(12, bold=True)

    draw.rectangle([0, 0, w, 62], fill=(24, 30, 42))
    draw.line([(0, 62), (w, 62)], fill=(56, 70, 92), width=1)
    draw.text((16, 9), title, fill=(242, 247, 255), font=f_title)
    draw.text((16, 36), subtitle, fill=(165, 195, 225), font=f_sub)

    # Legend strip right above plot
    lx = pad_l + 4
    ly = 68
    for name, _, col_rgb, _ in series:
        draw.rectangle([lx, ly + 4, lx + 14, ly + 11], fill=col_rgb)
        draw.text((lx + 18, ly), name, fill=(225, 234, 246), font=f_leg)
        lx += 18 + len(name) * 7 + 14
    if sec_series is not None:
        sname, _, scol_rgb, _ = sec_series
        draw.ellipse([lx, ly + 3, lx + 10, ly + 13], fill=scol_rgb)
        draw.text((lx + 14, ly), sname, fill=scol_rgb, font=f_leg)

    # Y ticks
    for k in range(n_yt + 1):
        val = y_max * k / n_yt
        gy = int(round(pad_t + plot_h * (1.0 - k / n_yt)))
        draw.text((10, gy - 7), f"{val:5.0f}", fill=(180, 196, 218), font=f_tick)
    draw.text((6, pad_t - 18), y_label, fill=(160, 185, 215), font=f_tick)

    if sec_series is not None:
        sname, _, scol_rgb, smax = sec_series
        for k in range(n_yt + 1):
            val = smax * k / n_yt
            gy = int(round(pad_t + plot_h * (1.0 - k / n_yt)))
            draw.text((pad_l + plot_w + 8, gy - 7), f"{val:4.1f}", fill=scol_rgb, font=f_tick)

    # Threshold line tags with crisp dark backdrop pills
    if hlines:
        for yv, lbl, col_rgb in hlines:
            if 0 <= yv <= y_max:
                gy = map_y(yv)
                tw_px = len(lbl) * 7 + 8
                tx = pad_l + plot_w - tw_px - 4
                ty = max(pad_t + 2, gy - 16)
                draw.rectangle([tx - 2, ty - 1, tx + tw_px, ty + 13], fill=(18, 22, 31))
                draw.text((tx + 2, ty), lbl, fill=col_rgb, font=f_tick)

    # X ticks
    n_xt = min(len(x_vals), 8)
    for xv in np.linspace(x_min, x_max, n_xt):
        gx = map_x(float(xv))
        draw.line([(gx, pad_t + plot_h), (gx, pad_t + plot_h + 5)], fill=(120, 140, 165), width=1)
        draw.text((gx - 12, pad_t + plot_h + 8), f"{xv:.0f}", fill=(180, 196, 218), font=f_tick)
    draw.text((pad_l + plot_w // 2 - 48, h - 22), x_label, fill=(165, 190, 218), font=f_tick)

    # Phase / Taxonomy color ribbon under X ticks
    if phase_labels and len(phase_labels) == len(x_vals):
        phase_pal = {
            "two_hand_weapon_aim": (255, 110, 80),
            "bimanual_cradle": (80, 225, 155),
            "phone_palm_hold": (70, 195, 255),
            "power_wrap": (255, 190, 70),
            "precision_pinch": (220, 120, 255),
            "light_touch_or_support": (245, 220, 100),
            "approach": (255, 150, 65),
            "no_contact": (70, 80, 98),
            "no_object": (42, 48, 60),
            "bimanual_symmetric_hold": (80, 225, 155),
            "R_stabilizer_L_actuator": (255, 175, 70),
            "L_stabilizer_R_actuator": (110, 190, 255),
            "unimanual_R_hold": (70, 195, 255),
        }
        ry1, ry2 = pad_t + plot_h + 28, pad_t + plot_h + 48
        n_p = len(phase_labels)
        # Group contiguous spans
        spans = []
        for idx, lbl in enumerate(phase_labels):
            if spans and spans[-1][2] == lbl:
                spans[-1][1] = idx
            else:
                spans.append([idx, idx, lbl])
        for s_i, e_i, lbl in spans:
            x1 = map_x(float(x_vals[s_i]))
            x2 = map_x(float(x_vals[min(e_i + 1, n_p - 1)])) if e_i + 1 < n_p else pad_l + plot_w
            if x2 <= x1:
                x2 = min(x1 + max(plot_w // max(n_p, 1), 6), pad_l + plot_w)
            col = phase_pal.get(lbl, (120, 130, 150))
            draw.rectangle([x1, ry1, x2, ry2], fill=col)
            short = lbl.replace("two_hand_weapon_aim", "2H-WEAP").replace("bimanual_cradle", "2H-CRADLE").replace(
                "phone_palm_hold", "PHONE-PALM"
            ).replace("light_touch_or_support", "TOUCH").replace("power_wrap", "WRAP").replace("no_contact", "FREE")
            if (x2 - x1) >= len(short) * 6 + 6:
                draw.text((x1 + 4, ry1 + 3), short, fill=(14, 18, 24), font=f_tick)

    draw.rectangle([0, 0, w - 1, h - 1], outline=(60, 74, 96), width=2)
    return np.asarray(pil)


def render_diagnostic_figure(
    out_path: Path,
    canonical_objects: dict[str, dict[str, Any]],
    ep_results: dict[str, dict[str, Any]],
) -> None:
    """
    Generate high-resolution 2400x1600 6-panel scientific figure:
      Row 1 (3D Canonical Oriented Objects + Contact Heatmaps + PCA Tight OBBs + Normals):
        [A] Pistol (0x2DF6DCC030BA4177) w/ ep01 peak two-hand contact overlay
        [B] Smartphone #1 (0x27FF07A669B198F4) w/ ep03 Actor 1 palm-hold overlay
        [C] Smartphone #2 (0xCB334A637B45CA42) w/ ep03 Actor 2 bimanual-cradle overlay
      Row 2 (Per-Finger Millimeter Distance Curves + Antipodal Stability + TTC & Bimanual Timeline):
        [D] ep01 Pistol Draw & Release: Per-finger L/R mm distances + L-R inter-hand separation
        [E] ep03 Smartphone #1 (Actor 1): Per-finger R distances + Antipodal Force-Closure score
        [F] ep03 Smartphone #2 (Actor 2): Bimanual L/R distance + TTC countdown + grasp taxonomy ribbon
    """
    pw, ph = 800, 760
    header_h = 84

    def get_pair_data(ep_key: str, mk: str, aid: int):
        res = ep_results.get(ep_key)
        if not res:
            return None
        d = res["_npz_data"]
        lbl = f"{mk}__actor{aid}"
        labels = list(d["pair_labels"])
        if lbl not in labels:
            return None
        return d, labels.index(lbl)

    # --- Top Row: 3D Canonical Oriented Point Clouds ---
    ph1_ext = canonical_objects["0x27FF07A669B198F4"]["obb"]["extents_mm"] if "0x27FF07A669B198F4" in canonical_objects else [0, 0, 0]
    top_specs = [
        (
            "0x2DF6DCC030BA4177",
            "ep01_pistol_aim_fire_reload",
            1,
            "A. Pistol (0x2DF6...4177) — Oriented Surface & Contact Heatmap",
            "Cross-ep fused normals (ep02) + ep01 peak two-hand contact overlay",
            42.0,
            -20.0,
        ),
        (
            "0x27FF07A669B198F4",
            "ep03_phone_grasp_selfie_duo",
            1,
            "B. Smartphone #1 (0x27FF...98F4) — Skin-Recovered Full Slab",
            f"ep03 Actor 1 right-hand opposing palm hold (PCA {ph1_ext[0]:.1f}x{ph1_ext[1]:.1f}x{ph1_ext[2]:.1f} mm)",
            -48.0,
            -18.0,
        ),
        (
            "0xCB334A637B45CA42",
            "ep03_phone_grasp_selfie_duo",
            2,
            "C. Smartphone #2 (0xCB33...CA42) — Bimanual Cradle Heatmap",
            "ep03 Actor 2 purified connected core + L/R contacting fingertips",
            36.0,
            -22.0,
        ),
    ]
    row1 = []
    for mk, ep_k, aid, title, sub, yaw, pitch in top_specs:
        if mk in canonical_objects:
            ov_lm, ov_d = None, None
            pd = get_pair_data(ep_k, mk, aid)
            if pd is not None:
                d, pi = pd
                pres = np.where(d["obj_present"][:, pi])[0]
                if len(pres) > 0:
                    mins = np.minimum(d["min_dist_L_mm"][pres, pi], d["min_dist_R_mm"][pres, pi])
                    best_ti = int(pres[int(np.argmin(mins))])
                    ov_lm = d["lm_local_m"][best_ti, pi].astype(np.float64)
                    ov_d = d["dist_mm"][best_ti, pi].astype(np.float64)
            row1.append(
                _render_3d_object_panel(
                    pw, ph, canonical_objects[mk], title, sub,
                    yaw_deg=yaw, pitch_deg=pitch,
                    overlay_lm_local=ov_lm, overlay_dist_mm=ov_d,
                )
            )
        else:
            row1.append(np.full((ph, pw, 3), 20, dtype=np.uint8))

    # --- Bottom Row: Quantitative Contact Physics & Kinematics Timelines ---
    row2 = []

    # Panel D: ep01 Pistol Draw (frames 0..3 per-finger L/R contact + L-R inter-hand separation)
    pd1 = get_pair_data("ep01_pistol_aim_fire_reload", "0x2DF6DCC030BA4177", 1)
    if pd1 is not None:
        d, pi = pd1
        pres = np.where(d["obj_present"][:, pi])[0]
        x1 = pres.astype(np.float64)
        d_mat = d["dist_mm"][pres, pi]  # (K, 42)
        f_colors = [
            (255, 105, 95),   # Thumb
            (85, 225, 145),   # Index
            (75, 190, 255),   # Middle
            (255, 200, 75),   # Ring
            (215, 130, 255),  # Pinky
        ]
        series_d = []
        for fi, fn in enumerate(FINGER_NAMES):
            # L hand fingers (active release during draw)
            vals = np.nanmin(d_mat[:, 1 + 4 * fi : 1 + 4 * (fi + 1)], axis=1)
            series_d.append((f"L_{fn[:3]}", vals, f_colors[fi], 2))
        # Also R min (stabilizing pistol grip)
        r_min = d["min_dist_R_mm"][pres, pi]
        series_d.append(("R_MIN(grip)", r_min, (255, 255, 255), 3))
        lr_sep = d["lr_wrist_dist_mm"][pres, pi] / 100.0  # decimeters on right axis or mm? Keep mm/100 = dm or m
        tax1 = [str(x) for x in d["grasp_taxonomy"][pres, pi]]
        l_min_ep1 = float(np.nanmin(d["min_dist_L_mm"][pres, pi]))
        l_max_ep1 = float(np.nanmax(d["min_dist_L_mm"][pres, pi]))
        r_med_ep1 = float(np.nanmedian(r_min))
        row2.append(
            _render_curve_panel(
                pw, ph,
                "D. ep01 Pistol Draw — Per-Finger Surface Distance & Release",
                f"L-hand releases slide ({l_min_ep1:.1f} -> {l_max_ep1:.0f} mm) while R-hand anchors grip (~{r_med_ep1:.1f} mm)",
                x1, "Frame Index (01_draw_f001..f004)", "Dist (mm)", 500.0,
                series_d,
                phase_labels=tax1,
                sec_series=("L-R Sep (m)", d["lr_wrist_dist_mm"][pres, pi] / 1000.0, (255, 155, 70), 0.7),
                hlines=[(15.0, "15mm contact", (90, 240, 140)), (40.0, "40mm near", (255, 210, 90))],
            )
        )
    else:
        row2.append(np.full((ph, pw, 3), 20, dtype=np.uint8))

    # Panel E: ep03 Smartphone #1 (Actor 1 right-hand palm hold across grasp_phone -> selfie_pose)
    pd3_1 = get_pair_data("ep03_phone_grasp_selfie_duo", "0x27FF07A669B198F4", 1)
    if pd3_1 is not None:
        d, pi = pd3_1
        pres = np.where(d["obj_present"][:, pi])[0]
        x3 = pres.astype(np.float64)
        d_mat = d["dist_mm"][pres, pi]
        f_colors = [
            (255, 105, 95),
            (85, 225, 145),
            (75, 190, 255),
            (255, 200, 75),
            (215, 130, 255),
        ]
        series_e = []
        for fi, fn in enumerate(FINGER_NAMES):
            s0 = NUM_LANDMARKS_PER_HAND + 1 + 4 * fi
            vals = np.nanmin(d_mat[:, s0 : s0 + 4], axis=1)
            series_e.append((f"R_{fn[:3]}", vals, f_colors[fi], 2))
        tax_e = [str(x) for x in d["grasp_taxonomy"][pres, pi]]
        anti_e = d["antipodal_effective"][pres, pi]
        row2.append(
            _render_curve_panel(
                pw, ph,
                "E. ep03 Smartphone #1 (Actor 1) — Finger Distances & Force-Closure",
                "Thumb (front) opposes Index/Mid/Ring/Pinky (back) across 12mm phone slab",
                x3, "Frame Index (f12..f33: grasp -> selfie)", "Dist (mm)", 100.0,
                series_e,
                phase_labels=tax_e,
                sec_series=("Antipodal", anti_e, (255, 140, 210), 1.1),
                hlines=[(15.0, "15mm contact", (90, 240, 140)), (40.0, "40mm near", (255, 210, 90))],
            )
        )
    else:
        row2.append(np.full((ph, pw, 3), 20, dtype=np.uint8))

    # Panel F: ep03 Smartphone #2 (Actor 2 bimanual approach -> cradle grasp + TTC + L-R distance)
    pd3_2 = get_pair_data("ep03_phone_grasp_selfie_duo", "0xCB334A637B45CA42", 2)
    if pd3_2 is not None:
        d, pi = pd3_2
        pres = np.where(d["obj_present"][:, pi])[0]
        x32 = pres.astype(np.float64)
        minL = d["min_dist_L_mm"][pres, pi]
        minR = d["min_dist_R_mm"][pres, pi]
        lr_d = d["lr_wrist_dist_mm"][pres, pi]
        ttc_l = d["ttc_L_s"][pres, pi]
        tax_f = [str(x) for x in d["grasp_taxonomy"][pres, pi]]
        series_f = [
            ("L_min", minL, (75, 190, 255), 3),
            ("R_min", minR, (255, 105, 95), 3),
            ("L-R Wrist", lr_d, (255, 210, 85), 2),
        ]
        r_min_32 = float(np.nanmin(minR))
        l_max_32 = float(np.nanmax(minL))
        l_min_32 = float(np.nanmin(minL))
        row2.append(
            _render_curve_panel(
                pw, ph,
                "F. ep03 Smartphone #2 (Actor 2) — Bimanual Approach, TTC & Cradle",
                f"R-hand stabilizes ({r_min_32:.1f} mm) while L-hand closes ({l_max_32:.0f} -> {l_min_32:.1f} mm) into 2H cradle",
                x32, "Frame Index (f04..f33: grasp -> selfie)", "Dist (mm)", 550.0,
                series_f,
                phase_labels=tax_f,
                sec_series=("L TTC (s)", ttc_l, (105, 255, 155), 3.0),
                hlines=[(15.0, "15mm contact", (90, 240, 140)), (40.0, "40mm near", (255, 210, 90))],
            )
        )
    else:
        row2.append(np.full((ph, pw, 3), 20, dtype=np.uint8))

    body = np.concatenate([np.concatenate(row1, axis=1), np.concatenate(row2, axis=1)], axis=0)
    full_w = body.shape[1]
    header = np.full((header_h, full_w, 3), [13, 17, 25], dtype=np.uint8)
    pil_h = Image.fromarray(header)
    dh = ImageDraw.Draw(pil_h)
    f_big = _load_font(28, bold=True)
    f_subh = _load_font(16, bold=False)
    dh.text(
        (22, 12),
        "Leonida-4D Fine-Grained Contact & Surface Physics Analysis (ep01 - ep04)",
        fill=(245, 249, 255),
        font=f_big,
    )
    dh.text(
        (22, 49),
        "Normal-Guided Multi-Frame Canonical Fusion (World G-Buffer Normals, Coherence > 0.994)  |  42-Landmark Phalanx Contact  |  Antipodal Stability & TTC",
        fill=(145, 195, 238),
        font=f_subh,
    )
    dh.line([(0, header_h - 2), (full_w, header_h - 2)], fill=(75, 125, 185), width=2)

    final_img = np.concatenate([np.asarray(pil_h), body], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_img).save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Leonida-4D Fine-Grained Manipulation & Contact-Rich 4D HOI Extractor"
    )
    ap.add_argument(
        "--episodes-root",
        type=Path,
        default=Path(os.environ.get("LEONIDA_EPISODES_ROOT", "./data/episodes")),
        help="Root directory containing episode folders (ep01..ep04)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("LEONIDA_FINE_CONTACT_OUT", "./data/fine_contact_hoi")),
        help="Output directory for NPZs, JSONs, oriented PLYs, and diagnostic PNG",
    )
    ap.add_argument("--voxel-m", type=float, default=0.004, help="Canonical surface fusion voxel size (m)")
    ap.add_argument("--sigma-tight-mm", type=float, default=10.0, help="Tight soft-contact Gaussian sigma (mm)")
    ap.add_argument("--sigma-broad-mm", type=float, default=20.0, help="Broad soft-contact Gaussian sigma (mm)")
    ap.add_argument("--contact-thresh-mm", type=float, default=15.0, help="Surface contact distance threshold (mm)")
    ap.add_argument("--near-thresh-mm", type=float, default=40.0, help="Near-contact distance threshold (mm)")
    ap.add_argument("--tip-extrap-ratio", type=float, default=0.60, help="Distal phalanx fingertip extrapolation ratio")
    ap.add_argument("--default-fps", type=float, default=5.0, help="Fallback FPS when moving-object speed calibration unavailable")
    args = ap.parse_args()

    if not args.episodes_root.exists():
        print(f"[ERROR] Episodes root does not exist: {args.episodes_root}", file=sys.stderr)
        return 1

    episode_dirs = sorted(
        p for p in args.episodes_root.iterdir() if p.is_dir() and (p / "annotations").exists()
    )
    if not episode_dirs:
        print(f"[ERROR] No episodes found under: {args.episodes_root}", file=sys.stderr)
        return 1

    print(f"[STAGE 1] Normal-Guided Multi-Frame Canonical Surface Fusion across {len(episode_dirs)} episodes...")
    canonical_objects, normal_verifications = stage1_canonical_surface_fusion(
        episode_dirs, voxel_m=args.voxel_m
    )
    for ep_n, ver in normal_verifications.items():
        print(
            f"  [NORMAL VERIFY] {ep_n}: space={ver['space']} "
            f"(world_med_cos={ver['world_med_cos']}, cam_med_cos={ver['cam_med_cos']})"
        )
    for mk, cobj in canonical_objects.items():
        obb = cobj["obb"]
        print(
            f"  [CANONICAL OBJ] {mk}: {len(cobj['pts'])} oriented pts ({cobj['fused_frames']}f), "
            f"med_coh={cobj['median_normal_coherence']:.4f}, "
            f"PCA OBB={obb['extents_mm']} mm ({obb['obb_volume_cm3']:.1f} cm3, "
            f"{obb['volume_reduction_vs_coarse_x']:.1f}x tighter than coarse 0.24m sphere)"
        )

    print("\n[STAGE 2] Per-Phalanx & Per-Fingertip Contact, Kinematics, TTC, Bimanual & Force-Closure Analysis...")
    ep_results: dict[str, dict[str, Any]] = {}
    for ep_dir in episode_dirs:
        res = stage2_contact_analysis(
            ep_dir,
            canonical_objects,
            args.out_dir,
            sigma_tight_mm=args.sigma_tight_mm,
            sigma_broad_mm=args.sigma_broad_mm,
            contact_thresh_mm=args.contact_thresh_mm,
            near_thresh_mm=args.near_thresh_mm,
            tip_ratio=args.tip_extrap_ratio,
            default_fps=args.default_fps,
        )
        ep_results[ep_dir.name] = res
        print(
            f"  [EPISODE OK] {res['episode']}: {res['total_frames']}f "
            f"(dt={res['effective_dt_s']}s / {res['effective_fps']}fps), pairs={len(res['pair_summaries'])}"
        )
        for ps in res["pair_summaries"]:
            print(
                f"    - {ps['pair_label']} (primary={ps['is_primary_actor']}): "
                f"present={ps['frames_present']}f, c15={ps['frames_contact_15mm']}f, "
                f"c40={ps['frames_near_contact_40mm']}f, min={ps['min_dist_overall_mm']}mm "
                f"(L={ps['min_dist_L_mm']}, R={ps['min_dist_R_mm']}), "
                f"antipodal_eff={ps['max_antipodal_effective']:.3f}, "
                f"tax={ps['grasp_taxonomy_counts']}"
            )

    print("\n[STAGE 3] Exporting Oriented Canonical PLYs (Albedo + Embedded Contact Heatmap) & Diagnostic Figure...")
    obj_dir = args.out_dir / "canonical_objects"
    obj_summaries = []
    for mk, cobj in sorted(canonical_objects.items()):
        pts, nrm, col = cobj["pts"], cobj["nrm"], cobj["col"]
        hm_by_lm = cobj["heatmap_by_lm"]
        hm_total = hm_by_lm.sum(axis=1)
        hm_max = float(np.max(hm_total)) if len(hm_total) else 0.0
        hm_norm = hm_total / max(hm_max, 1e-6) if hm_max > 1e-4 else np.zeros(len(pts))
        hm_cols = heatmap_rgb(hm_norm, col.astype(np.float64))

        ply_albedo = obj_dir / f"obj_{mk}_oriented.ply"
        ply_heatmap = obj_dir / f"obj_{mk}_contact_heatmap.ply"
        write_oriented_ply(ply_albedo, pts, nrm, col)
        write_oriented_ply(ply_heatmap, pts, nrm, hm_cols)

        # Top touched landmark on this object across all episodes
        lm_totals = hm_by_lm.sum(axis=0)
        top_lm_idx = np.argsort(lm_totals)[::-1][:5]
        top_surface_fingers = [
            {"landmark": LANDMARK_NAMES[int(k)], "accumulated_intensity": round(float(lm_totals[k]), 2)}
            for k in top_lm_idx
            if lm_totals[k] > 1e-2
        ]
        # Contact surface coverage fraction (points receiving heatmap >= 0.25 of peak, or >= 0.5 raw)
        touched_pts = int(np.sum(hm_total >= 0.5))
        obj_summaries.append(
            {
                "model_key": mk,
                "canonical_points": int(len(pts)),
                "raw_points_fused": int(cobj["raw_points"]),
                "fused_frames": int(cobj["fused_frames"]),
                "source_episodes": cobj["source_episodes"],
                "components_before_filter": int(cobj["components_before_filter"]),
                "median_normal_coherence": cobj["median_normal_coherence"],
                "mean_normal_coherence": cobj["mean_normal_coherence"],
                "pca_obb": cobj["obb"],
                "contact_heatmap_frames": int(cobj["heatmap_frames"]),
                "contact_surface_points_touched": touched_pts,
                "contact_surface_coverage_pct": round(100.0 * touched_pts / max(len(pts), 1), 2),
                "top_surface_contact_landmarks": top_surface_fingers,
                "oriented_ply": f"canonical_objects/{ply_albedo.name}",
                "contact_heatmap_ply": f"canonical_objects/{ply_heatmap.name}",
            }
        )
        print(
            f"  [PLY OK] {mk}: {ply_albedo.name} & {ply_heatmap.name} "
            f"(touched={touched_pts}/{len(pts)} pts = {100.0 * touched_pts / max(len(pts), 1):.1f}%)"
        )

    fig_path = args.out_dir / "fig_fine_contact_analysis.png"
    render_diagnostic_figure(fig_path, canonical_objects, ep_results)
    print(f"  [FIGURE OK] {fig_path}")

    # Aggregate global summary.json
    clean_ep_summaries = []
    global_tax: dict[str, int] = {}
    global_roles: dict[str, int] = {}
    total_frames = 0
    total_c15_pair_frames = 0
    total_c40_pair_frames = 0
    for ep_n, res in ep_results.items():
        total_frames += res["total_frames"]
        for ps in res["pair_summaries"]:
            if ps["is_primary_actor"]:
                total_c15_pair_frames += ps["frames_contact_15mm"]
                total_c40_pair_frames += ps["frames_near_contact_40mm"]
                for k, v in ps["grasp_taxonomy_counts"].items():
                    global_tax[k] = global_tax.get(k, 0) + v
                for k, v in ps["bimanual_role_counts"].items():
                    global_roles[k] = global_roles.get(k, 0) + v
        clean_ep_summaries.append({k: v for k, v in res.items() if not k.startswith("_")})

    summary = {
        "schema": "leonida4d_fine_contact_hoi_summary_v1",
        "euler_convention": "intrinsic_ZXY_plusY_forward",
        "normal_space_verification": normal_verifications,
        "parameters": {
            "voxel_m": args.voxel_m,
            "sigma_tight_mm": args.sigma_tight_mm,
            "sigma_broad_mm": args.sigma_broad_mm,
            "contact_thresh_mm": args.contact_thresh_mm,
            "near_thresh_mm": args.near_thresh_mm,
            "tip_extrap_ratio": args.tip_extrap_ratio,
            "landmarks_per_hand": NUM_LANDMARKS_PER_HAND,
            "landmarks_total": NUM_LANDMARKS_TOTAL,
        },
        "global_totals": {
            "episodes_processed": len(clean_ep_summaries),
            "total_frames": total_frames,
            "canonical_objects_fused": len(obj_summaries),
            "primary_pair_frames_contact_15mm": total_c15_pair_frames,
            "primary_pair_frames_near_contact_40mm": total_c40_pair_frames,
            "primary_grasp_taxonomy_counts": global_tax,
            "primary_bimanual_role_counts": global_roles,
        },
        "canonical_objects": obj_summaries,
        "episodes": clean_ep_summaries,
        "diagnostic_figure": fig_path.name,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY OK] {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
