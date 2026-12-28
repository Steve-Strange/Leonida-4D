#!/usr/bin/env python3
"""
Process raw GTA VI ResearchCapture dumps (D3D12 G-Buffers + ViceHook 3D/2D Skeletons & Cameras)
into publication-grade multi-modal CV / Robotics datasets + visual QA contact sheets.
"""
import os
import sys
import json
import glob
import math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from extract_hoi_modalities import (
    compute_hierarchical_part_and_object_masks,
    colorize_hierarchical_mask,
    export_3d_surface_ply,
    mine_episode_intent_segments,
)

RAW_ROOT = Path(r".\capture_runtime\raw")
OUT_ROOT = Path(r".\capture_runtime\dataset")

# Full-body + hand skeleton edges for 2D visual QA rendering
BODY_EDGES = [
    ("SKEL_PELVIS", "SKEL_SPINE0"), ("SKEL_SPINE0", "SKEL_SPINE1"),
    ("SKEL_SPINE1", "SKEL_SPINE2"), ("SKEL_SPINE2", "SKEL_SPINE3"),
    ("SKEL_SPINE3", "SKEL_NECK0"),  ("SKEL_NECK0", "SKEL_HEAD"),
    ("SKEL_SPINE3", "SKEL_NECK1"),  ("SKEL_NECK1", "SKEL_HEAD"),
    ("SKEL_SPINE3", "SKEL_L_CLAVICLE"), ("SKEL_L_CLAVICLE", "SKEL_L_UPPERARM"),
    ("SKEL_L_UPPERARM", "SKEL_L_FOREARM"), ("SKEL_L_FOREARM", "SKEL_L_HAND"),
    ("SKEL_SPINE3", "SKEL_R_CLAVICLE"), ("SKEL_R_CLAVICLE", "SKEL_R_UPPERARM"),
    ("SKEL_R_UPPERARM", "SKEL_R_FOREARM"), ("SKEL_R_FOREARM", "SKEL_R_HAND"),
    ("SKEL_PELVIS", "SKEL_L_THIGH"), ("SKEL_L_THIGH", "SKEL_L_CALF"),
    ("SKEL_L_CALF", "SKEL_L_FOOT"),  ("SKEL_L_FOOT", "SKEL_L_TOE0"),
    ("SKEL_PELVIS", "SKEL_R_THIGH"), ("SKEL_R_THIGH", "SKEL_R_CALF"),
    ("SKEL_R_CALF", "SKEL_R_FOOT"),  ("SKEL_R_FOOT", "SKEL_R_TOE0"),
]
HAND_EDGES = []
for side in ("L", "R"):
    hand = f"SKEL_{side}_HAND"
    for f in range(5):
        b0 = f"SKEL_{side}_FINGER{f}0"
        b1 = f"SKEL_{side}_FINGER{f}1"
        b2 = f"SKEL_{side}_FINGER{f}2"
        HAND_EDGES.extend([(hand, b0), (b0, b1), (b1, b2)])


def unpack_r11g11b10_float(raw_u32: np.ndarray) -> np.ndarray:
    """Decode DXGI_FORMAT_R11G11B10_FLOAT (uint32) into float32 (..., 3)."""
    def decode_f11(bits):
        exp = (bits >> 6) & 0x1F
        man = bits & 0x3F
        out = np.zeros_like(bits, dtype=np.float32)
        norm = (exp > 0) & (exp < 31)
        sub = (exp == 0) & (man != 0)
        out[norm] = (1.0 + man[norm] / 64.0) * np.ldexp(1.0, exp[norm].astype(np.int32) - 15)
        out[sub] = (man[sub] / 64.0) * (2.0 ** -14)
        return out

    def decode_f10(bits):
        exp = (bits >> 5) & 0x1F
        man = bits & 0x1F
        out = np.zeros_like(bits, dtype=np.float32)
        norm = (exp > 0) & (exp < 31)
        sub = (exp == 0) & (man != 0)
        out[norm] = (1.0 + man[norm] / 32.0) * np.ldexp(1.0, exp[norm].astype(np.int32) - 15)
        out[sub] = (man[sub] / 32.0) * (2.0 ** -14)
        return out

    r = decode_f11(raw_u32 & 0x7FF)
    g = decode_f11((raw_u32 >> 11) & 0x7FF)
    b = decode_f10((raw_u32 >> 22) & 0x3FF)
    return np.stack([r, g, b], axis=-1)


def decode_buffer(bin_path: Path, info: dict) -> np.ndarray:
    """Decode tightly-packed D3D12 texture dump based on DXGI_FORMAT."""
    w, h = int(info["width"]), int(info["height"])
    fmt = int(info["dxgi_format"])
    row_bytes = int(info["row_bytes"])
    raw = np.fromfile(bin_path, dtype=np.uint8)
    expected = row_bytes * h
    if raw.size < expected:
        raise ValueError(f"Short read {bin_path}: got {raw.size}, expected {expected}")
    raw = raw[:expected].reshape(h, row_bytes)

    # DXGI_FORMAT_R16G16B16A16_FLOAT = 10, TYPELESS = 9
    if fmt in (9, 10):
        arr = raw[:, : w * 8].view(np.float16).reshape(h, w, 4).astype(np.float32)
        return arr
    # DXGI_FORMAT_R32G32B32A32_FLOAT = 2
    if fmt in (1, 2):
        return raw[:, : w * 16].view(np.float32).reshape(h, w, 4)
    # DXGI_FORMAT_R11G11B10_FLOAT = 26
    if fmt == 26:
        u32 = raw[:, : w * 4].view(np.uint32).reshape(h, w)
        return unpack_r11g11b10_float(u32)
    # DXGI_FORMAT_R10G10B10A2_UNORM = 24, TYPELESS = 23
    if fmt in (23, 24):
        u32 = raw[:, : w * 4].view(np.uint32).reshape(h, w)
        r = ((u32 & 0x3FF) / 1023.0).astype(np.float32)
        g = (((u32 >> 10) & 0x3FF) / 1023.0).astype(np.float32)
        b = (((u32 >> 20) & 0x3FF) / 1023.0).astype(np.float32)
        return np.stack([r, g, b], axis=-1)
    # DXGI_FORMAT_R8G8B8A8_UNORM = 28, SRGB = 29, TYPELESS = 27
    if fmt in (27, 28, 29):
        return raw[:, : w * 4].reshape(h, w, 4).astype(np.float32) / 255.0
    # DXGI_FORMAT_B8G8R8A8_UNORM = 87, SRGB = 91
    if fmt in (87, 90, 91):
        bgra = raw[:, : w * 4].reshape(h, w, 4).astype(np.float32) / 255.0
        return bgra[:, :, [2, 1, 0, 3]]
    # DXGI_FORMAT_R32_FLOAT = 41, D32_FLOAT = 40, R32_TYPELESS = 39
    if fmt in (39, 40, 41):
        return raw[:, : w * 4].view(np.float32).reshape(h, w)
    # DXGI_FORMAT_R32G8X24_TYPELESS = 19, D32_FLOAT_S8X24_UINT = 20, R32_FLOAT_X8X24_TYPELESS = 21
    if fmt in (19, 20, 21):
        bpp = row_bytes // w
        if bpp == 4:
            return raw[:, : w * 4].view(np.float32).reshape(h, w)
        u32 = raw[:, : w * 8].view(np.float32).reshape(h, w, 2)
        return u32[:, :, 0]
    # DXGI_FORMAT_X32_TYPELESS_G8X24_UINT = 22, R8_UINT = 62, R8_UNORM = 61
    if fmt in (22, 60, 61, 62):
        return raw[:, :w].reshape(h, w).copy()
    # DXGI_FORMAT_R16G16_FLOAT = 34, TYPELESS = 33
    if fmt in (33, 34):
        return raw[:, : w * 4].view(np.float16).reshape(h, w, 2).astype(np.float32)
    # DXGI_FORMAT_R16_FLOAT = 54, TYPELESS = 53, D16_UNORM = 55, R16_UNORM = 56
    if fmt in (53, 54):
        return raw[:, : w * 2].view(np.float16).reshape(h, w).astype(np.float32)
    if fmt in (55, 56):
        return raw[:, : w * 2].view(np.uint16).reshape(h, w).astype(np.float32) / 65535.0

    raise ValueError(f"Unsupported DXGI format {fmt} (row_bytes={row_bytes}, w={w}, h={h})")


def aces_tonemap(hdr_rgb: np.ndarray, pre_exposure: float = 1.0) -> np.ndarray:
    """ACES filmic tonemap from linear HDR radiance to uint8 sRGB."""
    x = np.nan_to_num(hdr_rgb[:, :, :3], nan=0.0, posinf=10.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    if pre_exposure > 1e-4 and abs(pre_exposure - 1.0) > 1e-3:
        x = x / pre_exposure
    # Adaptive exposure safeguard if scene radiance scale is high/low
    med = float(np.percentile(x, 65))
    if med > 1e-5:
        gain = np.clip(0.28 / med, 0.15, 6.0)
        x = x * gain
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.where(y <= 0.0031308, y * 12.92, 1.055 * (y ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def reverse_z_to_meters(z_ndc: np.ndarray, gpu_meta: dict, near: float = 0.15, far: float = 10000.0) -> np.ndarray:
    """Convert reverse-Z NDC depth to linear camera-space depth in meters."""
    z = np.nan_to_num(z_ndc, nan=0.0, posinf=1.0, neginf=0.0)
    v2c = gpu_meta.get("view_to_clip")
    if v2c and len(v2c) == 16:
        # Darner rr.rs row-major ViewToClipMatrix: P[2][2] = v2c[10], P[3][2] = v2c[14], P[2][3] = -1
        # Clip_z = P[2][2]*z_view + P[3][2], Clip_w = -z_view  =>  z_ndc = -P[2][2] - P[3][2]/z_view
        # With z_cam_dist = -z_view (>0 in front of camera): z_ndc = -P[2][2] + P[3][2]/dist
        # => dist = P[3][2] / (z_ndc + P[2][2])
        p22 = float(v2c[10])
        p32 = float(v2c[14])
        if abs(p32) > 1e-5:
            denom = z + p22
            valid = denom > 1e-7
            dist = np.full_like(z, far, dtype=np.float32)
            dist[valid] = np.clip(p32 / denom[valid], near, far)
            return dist
    denom = z * (far - near) + near
    return np.clip((near * far) / np.maximum(denom, 1e-7), near, far)


def visualize_depth(depth_m: np.ndarray, max_m: float = 15.0) -> np.ndarray:
    """Visualize metric depth (meters) as RGB Turbo colormap (near=bright/warm, far=dark/cool)."""
    inv = np.clip(1.0 - np.log1p(np.clip(depth_m, 0.0, max_m)) / math.log1p(max_m), 0.0, 1.0)
    u8 = (inv * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def visualize_normals(norm_arr: np.ndarray) -> np.ndarray:
    """Visualize normal map (Nx, Ny, Nz) in [-1, 1] -> [0, 255] RGB."""
    n = np.nan_to_num(norm_arr[:, :, :3], nan=0.0)
    mag = np.linalg.norm(n, axis=-1, keepdims=True)
    n_unit = np.where(mag > 1e-5, n / np.maximum(mag, 1e-5), 0.0)
    rgb = np.clip((n_unit * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return rgb


def visualize_flow(mvec: np.ndarray, mv_scale=(1.0, 1.0)) -> np.ndarray:
    """Visualize 2D optical flow (dx, dy) in HSV color wheel."""
    h, w = mvec.shape[:2]
    fx = np.nan_to_num(mvec[:, :, 0], nan=0.0) * float(mv_scale[0])
    fy = np.nan_to_num(mvec[:, :, 1], nan=0.0) * float(mv_scale[1])
    # If motion vectors are normalized [-1, 1], scale to pixels for visibility
    if np.percentile(np.abs(fx), 99) < 0.25 and np.percentile(np.abs(fy), 99) < 0.25:
        fx = fx * w
        fy = fy * h
    mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=True)
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang / 2.0).astype(np.uint8)
    hsv[..., 1] = 255
    scale = max(float(np.percentile(mag, 98)), 2.0)
    hsv[..., 2] = np.clip((mag / scale) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def colorize_instance_mask(mask: np.ndarray) -> np.ndarray:
    palette = {
        0: (18, 20, 28),
        1: (255, 80, 90),    # Protagonist = Coral Red
        2: (60, 210, 255),   # NPC 2 = Cyan
        3: (110, 255, 110),  # NPC 3 = Green
        4: (255, 210, 60),   # NPC 4 = Gold
        5: (230, 120, 255),  # NPC 5 = Violet
        11: (255, 150, 70),  # Crowd 1 = Orange
        12: (90, 240, 200),  # Crowd 2 = Mint
        13: (240, 110, 190), # Crowd 3 = Pink
        14: (160, 200, 255), # Crowd 4 = Sky
    }
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = palette[0]
    for cid in np.unique(mask):
        if cid == 0:
            continue
        out[mask == cid] = palette.get(int(cid), (220, 120, 255))
    return out


def derive_3d_hand_masks(depth_m: np.ndarray, inst_mask: np.ndarray, actors: list, K: list, w: int, h: int):
    """
    Derive per-actor Left/Right hand pixel masks using exact 3D camera-space back-projection
    of the metric depth map matched against each actor's 16 3D hand+finger joints (SKEL_{L,R}_HAND + FINGER00..42).
    Output encoding: 0=bg, cid*2 - 1 = Left hand of actor cid, cid*2 = Right hand of actor cid.
    Also records per-actor L/R hand pixel count, visibility, and confirmed_absent status.
    """
    if depth_m is None or K is None:
        return None
    fx, fy = float(K[0][0]), float(K[1][1])
    cx, cy = float(K[0][2]), float(K[1][2])
    if fx < 10 or fy < 10:
        return None

    hand_mask = np.zeros((h, w), dtype=np.uint8)
    best_hand_d = np.full((h, w), np.inf, dtype=np.float32)
    for actor in actors:
        cid = int(actor.get("instance_id", 0))
        if cid <= 0 or cid >= 100:
            continue
        bones = actor.get("bones", {})
        hand_stats = {}
        for side_idx, side in enumerate(("L", "R")):
            side_key = "left" if side == "L" else "right"
            # Collect 3D cam points (positive Z = forward depth) for wrist + all 15 finger joints
            pts_3d = []
            pts_2d = []
            vis_cnt = 0
            on_scr_cnt = 0
            for bname, binfo in bones.items():
                if bname == f"SKEL_{side}_HAND" or bname.startswith(f"SKEL_{side}_FINGER"):
                    c3 = binfo.get("cam_3d")
                    p2 = binfo.get("pixel_2d")
                    if c3 is not None and c3[2] < -0.1:
                        # Convert RAGE view-space (Z negative forward) to OpenCV-style Z positive forward
                        pts_3d.append([c3[0], -c3[1], -c3[2]])
                    if p2 is not None:
                        pts_2d.append(p2)
                    if binfo.get("on_screen"):
                        on_scr_cnt += 1
                    if binfo.get("visible"):
                        vis_cnt += 1

            if on_scr_cnt == 0:
                hand_stats[side_key] = {"state": "confirmed_absent", "reason": "out_of_frame", "pixels": 0}
                continue
            if not pts_3d or not pts_2d:
                hand_stats[side_key] = {"state": "unknown", "pixels": 0}
                continue

            pts_3d_arr = np.asarray(pts_3d, dtype=np.float32)  # (J, 3)
            pts_2d_arr = np.asarray(pts_2d, dtype=np.float32)
            # Tight 2D ROI around the hand joints (+ padding) for fast vectorized 3D back-projection
            z_med = float(np.median(pts_3d_arr[:, 2]))
            pad_px = int(np.clip(0.16 * fx / max(z_med, 0.4), 35, 180))
            x1 = max(0, int(np.floor(pts_2d_arr[:, 0].min())) - pad_px)
            y1 = max(0, int(np.floor(pts_2d_arr[:, 1].min())) - pad_px)
            x2 = min(w, int(np.ceil(pts_2d_arr[:, 0].max())) + pad_px)
            y2 = min(h, int(np.ceil(pts_2d_arr[:, 1].max())) + pad_px)
            if x2 <= x1 or y2 <= y1:
                hand_stats[side_key] = {"state": "confirmed_absent", "reason": "out_of_frame", "pixels": 0}
                continue

            roi_d = depth_m[y1:y2, x1:x2]
            if inst_mask is not None and np.any(inst_mask == cid):
                roi_valid = (inst_mask[y1:y2, x1:x2] == cid) & (roi_d > 0.1) & (roi_d < 25.0)
            else:
                roi_valid = (roi_d > 0.1) & (roi_d < 25.0)

            ys, xs = np.nonzero(roi_valid)
            if ys.size == 0:
                hand_stats[side_key] = {"state": "occluded", "pixels": 0, "visible_joints": vis_cnt}
                continue

            gx = (xs + x1).astype(np.float32)
            gy = (ys + y1).astype(np.float32)
            gz = roi_d[ys, xs].astype(np.float32)
            X = (gx - cx) * gz / fx
            Y = (gy - cy) * gz / fy
            pix_3d = np.stack([X, Y, gz], axis=-1)  # (P, 3)

            # Minimum 3D distance to any hand/finger joint (0.075 m radius cleanly isolates hand from torso/face!)
            # Also exclude forearm pixels closer to SKEL_{L,R}_FOREARM than to SKEL_{L,R}_HAND
            diff = pix_3d[:, None, :] - pts_3d_arr[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            min_d = np.sqrt(np.min(d2, axis=1))
            keep = min_d < 0.082

            forearm = bones.get(f"SKEL_{side}_FOREARM", {}).get("cam_3d")
            wrist = bones.get(f"SKEL_{side}_HAND", {}).get("cam_3d")
            if forearm and wrist:
                fa3 = np.array([forearm[0], -forearm[1], -forearm[2]], dtype=np.float32)
                wr3 = np.array([wrist[0], -wrist[1], -wrist[2]], dtype=np.float32)
                # Keep pixels on the hand side of the wrist plane (allow 2.5cm wrist margin)
                axis = wr3 - fa3
                alen = float(np.linalg.norm(axis))
                if alen > 0.05:
                    u_ax = axis / alen
                    proj = np.sum((pix_3d - wr3[None, :]) * u_ax[None, :], axis=-1)
                    keep = keep & (proj > -0.025)

            k_xs = xs[keep] + x1
            k_ys = ys[keep] + y1
            k_d = min_d[keep]
            label_id = min(255, (cid - 1) * 2 + 1 + side_idx)
            # 3D minimum-distance competition cleanly separates touching Left/Right fingertips!
            closer = k_d < best_hand_d[k_ys, k_xs]
            w_xs = k_xs[closer]
            w_ys = k_ys[closer]
            hand_mask[w_ys, w_xs] = label_id
            best_hand_d[w_ys, w_xs] = k_d[closer]
            hand_stats[side_key] = {
                "state": "visible" if w_xs.size >= 40 else "occluded",
                "pixels": int(w_xs.size),
                "label_id": int(label_id),
                "visible_joints": int(vis_cnt),
                "bbox_xyxy": [int(w_xs.min()), int(w_ys.min()), int(w_xs.max()), int(w_ys.max())] if w_xs.size > 0 else None,
            }
        actor["hands_3d_derived"] = hand_stats
    return hand_mask


def draw_skeleton_overlay(rgb: np.ndarray, inst_mask: np.ndarray, actors: list) -> np.ndarray:
    vis = rgb.copy()
    h, w = vis.shape[:2]

    # Overlay semi-transparent instance masks + crisp contours
    if inst_mask is not None and np.any(inst_mask > 0):
        colors_rgb = {1: (255, 70, 80), 2: (40, 210, 255), 3: (90, 255, 110)}
        for cid in np.unique(inst_mask):
            if cid == 0:
                continue
            c = np.array(colors_rgb.get(int(cid), (220, 140, 255)), dtype=np.float32)
            m = (inst_mask == cid)
            vis[m] = np.clip(vis[m].astype(np.float32) * 0.72 + c * 0.28, 0, 255).astype(np.uint8)
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, tuple(int(x) for x in c), 2)

    actor_colors = {1: (255, 220, 50), 2: (80, 255, 180)}
    for actor in actors:
        cid = int(actor.get("instance_id", 1))
        if cid >= 100:
            continue  # keep QA overlay clean on primary subjects
        bones = actor.get("bones", {})
        col = actor_colors.get(cid, (200, 160, 255))

        # Draw mask tight bbox if computed
        if actor.get("mask_bbox_xyxy"):
            x1, y1, x2, y2 = [int(round(v)) for v in actor["mask_bbox_xyxy"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            label = f"id={cid} {actor.get('role','')} ({actor.get('bone_count',0)} bones)"
            cv2.putText(vis, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 1, cv2.LINE_AA)

        def pt2d(bname):
            b = bones.get(bname)
            if not b or not b.get("pixel_2d"):
                return None
            px, py = b["pixel_2d"]
            if -50 <= px <= w + 50 and -50 <= py <= h + 50:
                return (int(round(px)), int(round(py)))
            return None

        for a, b in BODY_EDGES:
            pa, pb = pt2d(a), pt2d(b)
            if pa and pb:
                cv2.line(vis, pa, pb, col, 2, cv2.LINE_AA)
        for a, b in HAND_EDGES:
            pa, pb = pt2d(a), pt2d(b)
            if pa and pb:
                cv2.line(vis, pa, pb, (255, 120, 220), 1, cv2.LINE_AA)

        for bname, binfo in bones.items():
            p = pt2d(bname)
            if not p:
                continue
            is_hand = "FINGER" in bname
            r = 2 if is_hand else 4
            dot_col = (0, 255, 80) if binfo.get("visible") else (255, 80, 0)
            cv2.circle(vis, p, r, dot_col, -1, cv2.LINE_AA)

    return vis


def make_panel(tiles: list, title_bar: str) -> np.ndarray:
    """Create a 2x3 visual QA contact panel."""
    tw, th = 640, 360
    rendered = []
    for label, img in tiles:
        if img is None:
            im = np.full((th, tw, 3), 24, dtype=np.uint8)
            cv2.putText(im, f"{label} (N/A)", (20, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2)
        else:
            im = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (tw, 30), (12, 14, 20), -1)
            cv2.putText(im, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 245, 255), 1, cv2.LINE_AA)
        rendered.append(im)
    while len(rendered) < 6:
        rendered.append(np.full((th, tw, 3), 18, dtype=np.uint8))
    row1 = np.concatenate(rendered[0:3], axis=1)
    row2 = np.concatenate(rendered[3:6], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    header = np.full((40, grid.shape[1], 3), 15, dtype=np.uint8)
    cv2.putText(header, title_bar, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 140), 2, cv2.LINE_AA)
    return np.concatenate([header, grid], axis=0)


def process_sequence(seq_dir: Path, out_root: Path = None) -> dict:
    seq_name = seq_dir.name
    out_seq = (out_root or OUT_ROOT) / seq_name
    for sub in ("rgb", "rgb_hdr_tonemapped", "depth", "depth_vis", "normal", "normal_vis",
                "albedo", "flow", "flow_vis", "skin_mask", "instance_mask", "instance_mask_vis",
                "hand_mask", "hand_mask_vis", "part_mask", "part_mask_vis", "object_mask", "mesh",
                "annotations", "qa_panels"):
        (out_seq / sub).mkdir(parents=True, exist_ok=True)

    gpu_files = sorted(p for p in seq_dir.glob("*_gpu.json") if "_hide_id" not in p.name)
    summary = {
        "sequence": seq_name,
        "num_frames": 0,
        "modalities": set(),
        "total_mask_pixels": 0,
        "depth_bone_errors_m": [],
        "reproj_errors_px": [],
        "qa_panels": [],
    }

    for gpath in gpu_files:
        prefix = gpath.name[:-len("_gpu.json")]
        mpath = seq_dir / f"{prefix}_meta.json"
        if not mpath.exists():
            continue

        gpu = json.loads(gpath.read_text(encoding="utf-8"))
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        bufs = gpu.get("buffers", {})

        # 1. Decode Output (HUD-less Ray-Reconstructed HDR RGB) & Window SDR BMP
        rgb_hdr_tm = None
        w, h = int(gpu.get("render_width", 0)), int(gpu.get("render_height", 0))
        if "output" in bufs:
            out_arr = decode_buffer(seq_dir / bufs["output"]["file"], bufs["output"])
            h, w = out_arr.shape[:2]
            rgb_hdr_tm = aces_tonemap(out_arr, float(gpu.get("pre_exposure", 1.0)))
            Image.fromarray(rgb_hdr_tm).save(out_seq / "rgb_hdr_tonemapped" / f"{prefix}.png")
            summary["modalities"].add("rgb_hdr_tonemapped")

        rgb_main = rgb_hdr_tm
        wbmp = seq_dir / f"{prefix}_window.bmp"
        if wbmp.exists():
            win_im = np.array(Image.open(wbmp).convert("RGB"))
            if win_im.shape[:2] != (h, w) and w > 0 and h > 0:
                win_im = cv2.resize(win_im, (w, h), interpolation=cv2.INTER_AREA)
            # Use window sRGB if non-black (PrintWindow sometimes returns black on DirectFlip; fallback cleanly to ACES HDR!)
            if float(win_im.mean()) > 4.0:
                rgb_main = win_im
                summary["modalities"].add("rgb_window_srgb")
        if rgb_main is not None:
            Image.fromarray(rgb_main).save(out_seq / "rgb" / f"{prefix}.png")
            summary["modalities"].add("rgb")

        # 2. Decode Metric Depth (+ Stencil)
        depth_m = None
        depth_vis = None
        cam_near = float(meta.get("camera", {}).get("near_clip", 0.15))
        cam_far = float(meta.get("camera", {}).get("far_clip", 10000.0))
        if "depth" in bufs:
            z_ndc = decode_buffer(seq_dir / bufs["depth"]["file"], bufs["depth"])
            if z_ndc.shape[:2] != (h, w) and w > 0 and h > 0:
                z_ndc = cv2.resize(z_ndc, (w, h), interpolation=cv2.INTER_NEAREST)
            depth_m = reverse_z_to_meters(z_ndc, gpu, cam_near, cam_far)
            np.save(out_seq / "depth" / f"{prefix}.npy", depth_m.astype(np.float32))
            depth_vis = visualize_depth(depth_m, max_m=12.0)
            Image.fromarray(depth_vis).save(out_seq / "depth_vis" / f"{prefix}.png")
            summary["modalities"].add("depth_meters")

        # 3. Decode Surface Normals
        norm_vis = None
        if "normals" in bufs:
            norm_arr = decode_buffer(seq_dir / bufs["normals"]["file"], bufs["normals"])
            if norm_arr.shape[:2] != (h, w) and w > 0 and h > 0:
                norm_arr = cv2.resize(norm_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            np.save(out_seq / "normal" / f"{prefix}.npy", norm_arr[:, :, :3].astype(np.float16))
            norm_vis = visualize_normals(norm_arr)
            Image.fromarray(norm_vis).save(out_seq / "normal_vis" / f"{prefix}.png")
            summary["modalities"].add("normals")

        # 4. Decode Diffuse Albedo
        albedo_img = None
        if "albedo" in bufs:
            alb_arr = decode_buffer(seq_dir / bufs["albedo"]["file"], bufs["albedo"])
            if alb_arr.shape[:2] != (h, w) and w > 0 and h > 0:
                alb_arr = cv2.resize(alb_arr, (w, h), interpolation=cv2.INTER_LINEAR)
            alb_rgb = np.clip(np.nan_to_num(alb_arr[:, :, :3], nan=0.0), 0.0, 1.0)
            alb_srgb = np.where(alb_rgb <= 0.0031308, alb_rgb * 12.92, 1.055 * (alb_rgb ** (1.0 / 2.4)) - 0.055)
            albedo_img = np.clip(alb_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
            Image.fromarray(albedo_img).save(out_seq / "albedo" / f"{prefix}.png")
            summary["modalities"].add("albedo")

        # 5. Decode Motion Vectors (Optical Flow)
        flow_vis = None
        if "mvec" in bufs:
            mv_arr = decode_buffer(seq_dir / bufs["mvec"]["file"], bufs["mvec"])
            if mv_arr.shape[:2] != (h, w) and w > 0 and h > 0:
                mv_arr = cv2.resize(mv_arr, (w, h), interpolation=cv2.INTER_NEAREST)
            np.save(out_seq / "flow" / f"{prefix}.npy", mv_arr.astype(np.float16))
            flow_vis = visualize_flow(mv_arr, gpu.get("mv_scale", [1.0, 1.0]))
            Image.fromarray(flow_vis).save(out_seq / "flow_vis" / f"{prefix}.png")
            summary["modalities"].add("optical_flow")

        # 6. Decode Skin SSS Mask
        skin_vis = None
        if "skin" in bufs:
            sk_arr = decode_buffer(seq_dir / bufs["skin"]["file"], bufs["skin"])
            if sk_arr.shape[:2] != (h, w) and w > 0 and h > 0:
                sk_arr = cv2.resize(sk_arr, (w, h), interpolation=cv2.INTER_LINEAR)
            sk_pos = np.maximum(np.nan_to_num(sk_arr, nan=0.0), 0.0)
            vmax = max(float(np.percentile(sk_pos[sk_pos > 0], 98)) if np.any(sk_pos > 0) else 1.0, 1e-4)
            sk_u8 = np.clip((sk_pos / vmax) * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(sk_u8).save(out_seq / "skin_mask" / f"{prefix}.png")
            skin_vis = cv2.cvtColor(cv2.applyColorMap(sk_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            summary["modalities"].add("skin_sss_mask")

        # 7. Compute Pixel-Exact Instance Segmentation Mask via Multi-Pass Depth Differencing!
        #    Plus morphological TAA-edge-hairline cleanup + 2D skeleton-region filtering!
        inst_mask = None
        inst_vis = None
        hide_files = sorted(seq_dir.glob(f"{prefix}_hide_id*_gpu.json"))
        if depth_m is not None and hide_files:
            inst_mask = np.zeros((h, w), dtype=np.uint8)
            best_depth = np.full((h, w), np.inf, dtype=np.float32)
            actor_by_id = {int(a.get("instance_id", -1)): a for a in meta.get("actors", [])}
            kernel3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            for hgf in hide_files:
                tag = hgf.name[len(prefix) + len("_hide_id"):-len("_gpu.json")]
                cid = int(tag)
                hgpu = json.loads(hgf.read_text(encoding="utf-8"))
                hbufs = hgpu.get("buffers", {})
                if "depth" not in hbufs:
                    continue
                hz = decode_buffer(seq_dir / hbufs["depth"]["file"], hbufs["depth"])
                if hz.shape[:2] != (h, w):
                    hz = cv2.resize(hz, (w, h), interpolation=cv2.INTER_NEAREST)
                hdepth_m = reverse_z_to_meters(hz, hgpu, cam_near, cam_far)
                delta_m = hdepth_m - depth_m
                raw_bin = ((delta_m > 0.05) & (depth_m < 25.0)).astype(np.uint8)
                # Remove 1-px TAA edge jitter hairlines on background walls/furniture while preserving fingers/hair
                opened = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, kernel3)
                num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
                clean_bin = np.zeros_like(opened)
                # Gate components to overlap the actor's expanded 2D skeleton bbox (if available)
                actor_meta = actor_by_id.get(cid)
                bx1, by1, bx2, by2 = 0, 0, w, h
                has_bbox = False
                if actor_meta and actor_meta.get("bbox_2d_norm"):
                    nb = actor_meta["bbox_2d_norm"]
                    pad_x = max(140, int((nb[2] - nb[0]) * w * 0.45))
                    pad_y = max(140, int((nb[3] - nb[1]) * h * 0.35))
                    bx1 = max(0, int(nb[0] * w) - pad_x)
                    by1 = max(0, int(nb[1] * h) - pad_y)
                    bx2 = min(w, int(nb[2] * w) + pad_x)
                    by2 = min(h, int(nb[3] * h) + pad_y)
                    has_bbox = True
                for cc in range(1, num_cc):
                    area = int(stats[cc, cv2.CC_STAT_AREA])
                    if area < 40:
                        continue
                    if has_bbox:
                        cx = stats[cc, cv2.CC_STAT_LEFT]
                        cy = stats[cc, cv2.CC_STAT_TOP]
                        cw = stats[cc, cv2.CC_STAT_WIDTH]
                        ch = stats[cc, cv2.CC_STAT_HEIGHT]
                        if (cx + cw) < bx1 or cx > bx2 or (cy + ch) < by1 or cy > by2:
                            continue
                    clean_bin[labels == cc] = 1
                # Restore fine silhouette detail (hair/fingers) strictly adjacent to validated body components
                dil = cv2.dilate(clean_bin, np.ones((7, 7), np.uint8))
                actor_px = (raw_bin > 0) & (dil > 0)
                take = actor_px & (depth_m < best_depth)
                inst_mask[take] = cid
                best_depth[take] = depth_m[take]

            Image.fromarray(inst_mask).save(out_seq / "instance_mask" / f"{prefix}.png")
            inst_vis = colorize_instance_mask(inst_mask)
            Image.fromarray(inst_vis).save(out_seq / "instance_mask_vis" / f"{prefix}.png")
            summary["modalities"].add("instance_mask_exact")
            summary["total_mask_pixels"] += int(np.sum(inst_mask > 0))

        # 8. Enrich Skeleton & Camera Annotations with pixel coords, 3D camera-space coords, exact K, and geometric validation!
        w2v = np.array(gpu["world_to_view"], dtype=np.float64).reshape(4, 4) if gpu.get("world_to_view") else None
        v2c = np.array(gpu["view_to_clip"], dtype=np.float64).reshape(4, 4) if gpu.get("view_to_clip") else None
        K = None
        if v2c is not None:
            fx = abs(v2c[0, 0]) * w * 0.5
            fy = abs(v2c[1, 1]) * h * 0.5
            cx = w * 0.5
            cy = h * 0.5
            K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

        actors = meta.get("actors", [])
        for actor in actors:
            cid = int(actor.get("instance_id", 0))
            if inst_mask is not None and cid > 0 and cid < 100:
                ys, xs = np.where(inst_mask == cid)
                actor["mask_pixel_count"] = int(xs.size)
                if xs.size > 0:
                    actor["mask_bbox_xyxy"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            for bname, binfo in actor.get("bones", {}).items():
                sc = binfo.get("screen")
                if sc is not None:
                    px, py = float(sc[0]) * w, float(sc[1]) * h
                    binfo["pixel_2d"] = [round(px, 2), round(py, 2)]
                wp = binfo.get("world")
                if wp is not None and w2v is not None:
                    # Row-vector convention used in Darner rr.rs: p_view = [x,y,z,1] @ w2v
                    p_h = np.array([wp[0], wp[1], wp[2], 1.0], dtype=np.float64)
                    p_cam = p_h @ w2v
                    binfo["cam_3d"] = [round(float(p_cam[0]), 4), round(float(p_cam[1]), 4), round(float(p_cam[2]), 4)]
                    if v2c is not None and p_cam[2] < -1e-4:
                        p_clip = p_cam @ v2c
                        if abs(p_clip[3]) > 1e-6:
                            ndc_x = p_clip[0] / p_clip[3]
                            ndc_y = p_clip[1] / p_clip[3]
                            rx = (ndc_x * 0.5 + 0.5) * w
                            ry = (0.5 - ndc_y * 0.5) * h
                            binfo["reproj_2d"] = [round(float(rx), 2), round(float(ry), 2)]
                            if binfo.get("pixel_2d"):
                                err = math.hypot(rx - binfo["pixel_2d"][0], ry - binfo["pixel_2d"][1])
                                summary["reproj_errors_px"].append(err)
                    # Cross-check metric depth buffer against 3D bone distance on torso!
                    if bname == "SKEL_SPINE2" and depth_m is not None and binfo.get("pixel_2d") and binfo.get("visible"):
                        ix, iy = int(round(binfo["pixel_2d"][0])), int(round(binfo["pixel_2d"][1]))
                        if 0 <= ix < w and 0 <= iy < h:
                            d_buf = float(depth_m[iy, ix])
                            d_bone = abs(float(p_cam[2]))
                            if d_buf < 50.0 and d_bone < 50.0:
                                summary["depth_bone_errors_m"].append(abs(d_buf - d_bone))

        # 8b. Derive 3D-geometry-separated Left/Right Hand Masks + 12-Part Parsing + 3D Object/Weapon Mask + 3D PLY Mesh!
        hand_mask = derive_3d_hand_masks(depth_m, inst_mask, actors, K, w, h)
        if hand_mask is not None and np.any(hand_mask > 0):
            Image.fromarray(hand_mask).save(out_seq / "hand_mask" / f"{prefix}.png")
            hm_vis = np.zeros((h, w, 3), dtype=np.uint8)
            for hid in np.unique(hand_mask):
                if hid == 0: continue
                hm_vis[hand_mask == hid] = (40, 180, 255) if (hid % 2 == 1) else (255, 90, 60)
            Image.fromarray(hm_vis).save(out_seq / "hand_mask_vis" / f"{prefix}.png")
            summary["modalities"].add("derived_hand_mask_lr")

        objects = meta.get("objects", [])
        part_mask, inst_mask_eff, obj_mask = compute_hierarchical_part_and_object_masks(
            depth_m, inst_mask, hand_mask, actors, objects, K, w2v, w, h
        )
        # On live dynamic video frames where exact hide-pass mask was absent, save the 3D-capsule dynamic person mask!
        if inst_mask is None and inst_mask_eff is not None and np.any(inst_mask_eff > 0):
            inst_mask = inst_mask_eff
            Image.fromarray(inst_mask).save(out_seq / "instance_mask" / f"{prefix}.png")
            inst_vis = colorize_instance_mask(inst_mask)
            Image.fromarray(inst_vis).save(out_seq / "instance_mask_vis" / f"{prefix}.png")
            summary["modalities"].add("instance_mask_3d_dynamic")
            summary["total_mask_pixels"] += int(np.sum(inst_mask > 0))
        if part_mask is not None and np.any(part_mask > 0):
            Image.fromarray(part_mask).save(out_seq / "part_mask" / f"{prefix}.png")
            Image.fromarray(colorize_hierarchical_mask(part_mask, obj_mask)).save(out_seq / "part_mask_vis" / f"{prefix}.png")
            summary["modalities"].add("part_mask_12class")
        if obj_mask is not None and np.any(obj_mask > 0):
            Image.fromarray(obj_mask).save(out_seq / "object_mask" / f"{prefix}.png")
            summary["modalities"].add("object_mask_3d")

        norm_for_ply = norm_arr if ("normals" in bufs and norm_vis is not None) else None
        ply_pts = export_3d_surface_ply(
            out_seq / "mesh" / f"{prefix}.ply", rgb_main, depth_m, norm_for_ply, inst_mask, obj_mask, K, stride=4
        )
        if ply_pts > 0:
            summary["modalities"].add("mesh_3d_ply")

        unified = {
            "sequence": seq_name,
            "frame_id": prefix,
            "action": meta.get("action"),
            "scene_tag": meta.get("scene_tag", ""),
            "lighting_tag": meta.get("lighting_tag", ""),
            "resolution": [w, h],
            "camera": {
                **meta.get("camera", {}),
                "intrinsics_K": K,
                "world_to_view": gpu.get("world_to_view"),
                "view_to_clip": gpu.get("view_to_clip"),
                "jitter": gpu.get("jitter"),
                "mv_scale": gpu.get("mv_scale"),
            },
            "files": {
                "rgb": f"rgb/{prefix}.png",
                "rgb_hdr_tonemapped": f"rgb_hdr_tonemapped/{prefix}.png" if rgb_hdr_tm is not None else None,
                "depth_npy": f"depth/{prefix}.npy" if depth_m is not None else None,
                "normal_npy": f"normal/{prefix}.npy" if norm_vis is not None else None,
                "albedo_png": f"albedo/{prefix}.png" if albedo_img is not None else None,
                "flow_npy": f"flow/{prefix}.npy" if flow_vis is not None else None,
                "skin_mask_png": f"skin_mask/{prefix}.png" if skin_vis is not None else None,
                "instance_mask_png": f"instance_mask/{prefix}.png" if inst_mask is not None else None,
                "hand_mask_png": f"hand_mask/{prefix}.png" if (hand_mask is not None and np.any(hand_mask > 0)) else None,
                "part_mask_png": f"part_mask/{prefix}.png" if (part_mask is not None and np.any(part_mask > 0)) else None,
                "object_mask_png": f"object_mask/{prefix}.png" if (obj_mask is not None and np.any(obj_mask > 0)) else None,
                "mesh_ply": f"mesh/{prefix}.ply" if ply_pts > 0 else None,
            },
            "actors": actors,
            "objects": objects,
        }
        (out_seq / "annotations" / f"{prefix}.json").write_text(
            json.dumps(unified, indent=2), encoding="utf-8"
        )
        summary["modalities"].add("skeleton_3d_2d")

        # 9. Render 2x3 visual QA panel for selected frames
        if rgb_main is not None:
            skel_overlay = draw_skeleton_overlay(rgb_main, inst_mask, actors)
            if "dynamic" in seq_name:
                tile6_label = "Skin SSS Mask (RR Guide)" if skin_vis is not None else "Optical Flow (Motion Vectors)"
                tile6_img = skin_vis if skin_vis is not None else flow_vis
            else:
                tile6_label = "Skin SSS Mask (RR Guide)" if skin_vis is not None else "Optical Flow (Motion Vectors)"
                tile6_img = skin_vis if skin_vis is not None else flow_vis
            tile2_label = "Exact Instance Mask (Depth-Diff)" if inst_vis is not None else "Optical Flow (Motion Vectors)"
            tile2_img = inst_vis if inst_vis is not None else flow_vis
            panel = make_panel(
                [
                    ("RGB + 3D/2D Skeleton & Mask Contour", skel_overlay),
                    (tile2_label, tile2_img),
                    ("Metric Depth (meters, Reverse-Z)", depth_vis),
                    ("Surface Normals (G-Buffer)", norm_vis),
                    ("Diffuse Albedo (Intrinsic)", albedo_img),
                    (tile6_label, tile6_img),
                ],
                f"{seq_name} / {prefix} | action={meta.get('action')} | actors={len([a for a in actors if a.get('instance_id',0)<100])} | {w}x{h}"
            )
            panel_path = out_seq / "qa_panels" / f"{prefix}_panel.png"
            Image.fromarray(panel).save(panel_path)
            summary["qa_panels"].append(str(panel_path))

        summary["num_frames"] += 1

    mine_episode_intent_segments(out_seq)
    summary["modalities"] = sorted(summary["modalities"])
    if summary["depth_bone_errors_m"]:
        summary["median_depth_vs_bone_err_m"] = round(float(np.median(summary["depth_bone_errors_m"])), 4)
    if summary["reproj_errors_px"]:
        summary["median_reproj_err_px"] = round(float(np.median(summary["reproj_errors_px"])), 3)
    del summary["depth_bone_errors_m"]
    del summary["reproj_errors_px"]
    return summary


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--seq", type=str, default=None, help="Process only one sequence folder name")
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.seq:
        sd = args.raw_root / args.seq
        if not sd.exists():
            print(f"Sequence not found: {sd}")
            return 1
        s = process_sequence(sd, args.out_root)
        print(f"[OK] {s['sequence']}: {s['num_frames']} frames | mask_px={s['total_mask_pixels']} | "
              f"depth_err={s.get('median_depth_vs_bone_err_m')}m | reproj_err={s.get('median_reproj_err_px')}px")
        return 0

    seq_dirs = sorted(p for p in args.raw_root.iterdir() if p.is_dir() and p.name != "hdris") if args.raw_root.exists() else []
    if not seq_dirs:
        print(f"No sequences found in {args.raw_root}")
        return 1

    report = {"dataset_root": str(args.out_root), "sequences": [], "total_frames": 0}
    index_rows = []
    for sd in seq_dirs:
        s = process_sequence(sd, args.out_root)
        report["sequences"].append(s)
        report["total_frames"] += s["num_frames"]
        ann_dir = args.out_root / sd.name / "annotations"
        for ap_f in sorted(ann_dir.glob("*.json")):
            a = json.loads(ap_f.read_text(encoding="utf-8"))
            primary = [x for x in a.get("actors", []) if int(x.get("instance_id", 0)) < 100]
            index_rows.append({
                "sequence": a["sequence"],
                "frame_id": a["frame_id"],
                "scene_tag": a.get("scene_tag", ""),
                "lighting_tag": a.get("lighting_tag", ""),
                "action": a.get("action", ""),
                "cam_type": a.get("camera", {}).get("cam_type", "exo"),
                "cam_tag": a.get("camera", {}).get("cam_tag", "exo"),
                "num_actors": len(primary),
                "has_instance_mask": bool(a["files"].get("instance_mask_png")),
                "has_hand_mask": bool(a["files"].get("hand_mask_png")),
                "has_depth": bool(a["files"].get("depth_npy")),
                "has_normal": bool(a["files"].get("normal_npy")),
                "has_flow": bool(a["files"].get("flow_npy")),
                "annotation_rel": f"{sd.name}/annotations/{ap_f.name}",
                "rgb_rel": f"{sd.name}/{a['files']['rgb']}",
            })
        print(f"[OK] {s['sequence']}: {s['num_frames']} frames | modalities={s['modalities']} | "
              f"mask_px={s['total_mask_pixels']} | depth_err={s.get('median_depth_vs_bone_err_m')}m | "
              f"reproj_err={s.get('median_reproj_err_px')}px")

    (args.out_root / "dataset_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(args.out_root / "gta6_mv_bench_index.jsonl", "w", encoding="utf-8") as f:
        for r in index_rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nDataset summary written to {args.out_root / 'dataset_summary.json'} (total={report['total_frames']} multi-modal frames, index={len(index_rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
