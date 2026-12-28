#!/usr/bin/env python3
"""
Hierarchical Multi-Level Masking, 3D Object OBB Segmentation, 3D Surface Mesh (.ply) Export,
and Temporal Intent/Phase Segment Mining for GTA VI ResearchCapture.

Produces per frame (works on BOTH frozen multi-pass AND live dynamic video frames!):
  - Level 1: Per-Person Instance Mask (exact depth-diff when frozen; 3D-capsule+depth on live video)
  - Level 2: 12-Class Anatomical Body-Part Parsing Mask (Head, Torso, L/R Arms, L/R Hands, L/R Legs)
  - Level 3: Bilateral Left/Right Hand Mask (3D minimum-distance fingertip competition)
  - Level 4: Per-Object / Handheld Weapon / Prop Mask (depth-diff or 3D OBB SE(3) + metric depth)
  - 3D Colored Metric Surface Point-Cloud / Mesh (.ply with xyz + normals + rgb)
  - Temporal Episode Intent/Phase Segmentation (episode_segments.json)
"""
import json
import math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

# 12-class anatomical body-part definitions: (part_id, name, segments[(bone_a, bone_b, radius_m)])
PART_DEFS = [
    (1,  "head_face",  [("SKEL_NECK1", "SKEL_HEAD", 0.145), ("SKEL_HEAD", "SKEL_HEAD", 0.155)]),
    (2,  "torso",      [("SKEL_PELVIS", "SKEL_SPINE2", 0.215), ("SKEL_SPINE2", "SKEL_SPINE3", 0.220),
                        ("SKEL_L_CLAVICLE", "SKEL_R_CLAVICLE", 0.165), ("SKEL_L_THIGH", "SKEL_R_THIGH", 0.165)]),
    (3,  "l_upperarm", [("SKEL_L_CLAVICLE", "SKEL_L_UPPERARM", 0.105), ("SKEL_L_UPPERARM", "SKEL_L_FOREARM", 0.095)]),
    (4,  "l_forearm",  [("SKEL_L_FOREARM", "SKEL_L_HAND", 0.078)]),
    (5,  "l_hand",     []),  # populated dynamically from 16 L hand+finger bones
    (6,  "r_upperarm", [("SKEL_R_CLAVICLE", "SKEL_R_UPPERARM", 0.105), ("SKEL_R_UPPERARM", "SKEL_R_FOREARM", 0.095)]),
    (7,  "r_forearm",  [("SKEL_R_FOREARM", "SKEL_R_HAND", 0.078)]),
    (8,  "r_hand",     []),  # populated dynamically from 16 R hand+finger bones
    (9,  "l_thigh",    [("SKEL_L_THIGH", "SKEL_L_CALF", 0.135)]),
    (10, "l_calf_foot",[("SKEL_L_CALF", "SKEL_L_FOOT", 0.095), ("SKEL_L_FOOT", "SKEL_L_TOE0", 0.090)]),
    (11, "r_thigh",    [("SKEL_R_THIGH", "SKEL_R_CALF", 0.135)]),
    (12, "r_calf_foot",[("SKEL_R_CALF", "SKEL_R_FOOT", 0.095), ("SKEL_R_FOOT", "SKEL_R_TOE0", 0.090)]),
]

PART_PALETTE = {
    0:  (14, 16, 22),
    1:  (255, 220, 110),  # Head/Face = Warm Yellow
    2:  (90, 130, 210),   # Torso = Steel Blue
    3:  (80, 195, 130),   # L UpperArm = Mint
    4:  (60, 230, 180),   # L Forearm = Aqua
    5:  (40, 180, 255),   # L Hand = Bright Cyan-Blue
    6:  (220, 120, 90),   # R UpperArm = Terracotta
    7:  (245, 145, 70),   # R Forearm = Orange
    8:  (255, 65, 65),    # R Hand = Bright Red
    9:  (140, 100, 210),  # L Thigh = Purple
    10: (175, 130, 240),  # L Calf/Foot = Lavender
    11: (190, 90, 160),   # R Thigh = Magenta
    12: (230, 125, 195),  # R Calf/Foot = Pink
    20: (255, 255, 70),   # Held Weapon / Interacted Object = Electric Yellow!
}


def _cam_pt(bones: dict, name: str):
    b = bones.get(name)
    if not b or not b.get("cam_3d"):
        return None
    c = b["cam_3d"]
    if c[2] >= -0.05:
        return None
    # Convert RAGE view space (-Z forward, +Y up) -> OpenCV camera space (+Z forward, +Y down)
    return np.array([c[0], -c[1], -c[2]], dtype=np.float32)


def _point_to_segment_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-8:
        d = pts - a[None, :]
        return np.sqrt(np.sum(d * d, axis=-1))
    t = np.clip(np.sum((pts - a[None, :]) * ab[None, :], axis=-1) / ab2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    d = pts - proj
    return np.sqrt(np.sum(d * d, axis=-1))


def compute_hierarchical_part_and_object_masks(
    depth_m: np.ndarray,
    inst_mask: np.ndarray,
    hand_mask: np.ndarray,
    actors: list,
    objects: list,
    K: list,
    w2v: np.ndarray,
    w: int,
    h: int,
    skin_u8: np.ndarray = None,
):
    """
    Compute:
      - part_mask (uint8 HxW): 1..12 anatomical body parts (+ 20.. for objects in combined vis)
      - dyn_inst_mask (uint8 HxW): if inst_mask is None (live dynamic frame), synthesizes crisp 3D-depth person mask!
      - obj_mask (uint8 HxW): 1..K per-object / handheld weapon mask via 3D OBB SE(3) + metric depth!
    """
    if depth_m is None or K is None:
        return None, inst_mask, None
    fx, fy = float(K[0][0]), float(K[1][1])
    cx, cy = float(K[0][2]), float(K[1][2])
    if fx < 10 or fy < 10:
        return None, inst_mask, None

    part_mask = np.zeros((h, w), dtype=np.uint8)
    best_part_norm_d = np.full((h, w), np.inf, dtype=np.float32)
    have_exact_inst = (inst_mask is not None and np.any(inst_mask > 0))
    out_inst = inst_mask.copy() if have_exact_inst else np.zeros((h, w), dtype=np.uint8)
    best_inst_d = np.full((h, w), np.inf, dtype=np.float32)

    for actor in actors:
        cid = int(actor.get("instance_id", 0))
        if cid <= 0 or cid >= 100:
            continue
        bones = actor.get("bones", {})
        pts_2d = [b["pixel_2d"] for b in bones.values() if b.get("pixel_2d")]
        if len(pts_2d) < 5:
            continue
        arr2 = np.asarray(pts_2d, dtype=np.float32)
        pad = 130
        x1 = max(0, int(np.floor(arr2[:, 0].min())) - pad)
        y1 = max(0, int(np.floor(arr2[:, 1].min())) - pad)
        x2 = min(w, int(np.ceil(arr2[:, 0].max())) + pad)
        y2 = min(h, int(np.ceil(arr2[:, 1].max())) + pad)
        if x2 <= x1 or y2 <= y1:
            continue

        roi_d = depth_m[y1:y2, x1:x2]
        if have_exact_inst and np.any(inst_mask[y1:y2, x1:x2] == cid):
            roi_valid = (inst_mask[y1:y2, x1:x2] == cid) & (roi_d > 0.15) & (roi_d < 30.0)
            max_norm_thresh = 2.6  # assign every exact person pixel to its closest body part!
        else:
            # Live dynamic video frame without hide-pass: gate strictly by 3D capsule radius!
            roi_valid = (roi_d > 0.20) & (roi_d < 25.0)
            max_norm_thresh = 1.05

        ys, xs = np.nonzero(roi_valid)
        if ys.size == 0:
            continue
        gx = (xs + x1).astype(np.float32)
        gy = (ys + y1).astype(np.float32)
        gz = roi_d[ys, xs].astype(np.float32)
        pix_3d = np.stack([(gx - cx) * gz / fx, (gy - cy) * gz / fy, gz], axis=-1)

        # Evaluate each anatomical body part in 3D camera metric space
        roi_best_nd = np.full(ys.size, np.inf, dtype=np.float32)
        roi_best_pid = np.zeros(ys.size, dtype=np.uint8)

        for pid, pname, segs in PART_DEFS:
            if pid in (5, 8):
                side = "L" if pid == 5 else "R"
                hpts = []
                for bname in bones:
                    if bname == f"SKEL_{side}_HAND" or bname.startswith(f"SKEL_{side}_FINGER"):
                        pt = _cam_pt(bones, bname)
                        if pt is not None:
                            hpts.append(pt)
                if not hpts:
                    continue
                hp_arr = np.stack(hpts, axis=0)
                # Fast vectorized distance to closest hand/finger joint
                min_d = np.full(ys.size, np.inf, dtype=np.float32)
                for j in range(hp_arr.shape[0]):
                    dv = pix_3d - hp_arr[j][None, :]
                    d = np.sqrt(np.sum(dv * dv, axis=-1))
                    min_d = np.minimum(min_d, d)
                nd = min_d / 0.080
                better = (nd < roi_best_nd) & (nd < max_norm_thresh)
                roi_best_nd[better] = nd[better]
                roi_best_pid[better] = pid
                continue

            for ba, bb, rad in segs:
                pa, pb = _cam_pt(bones, ba), _cam_pt(bones, bb)
                if pa is None or pb is None:
                    continue
                if pid == 1 and ba == "SKEL_HEAD" and bb == "SKEL_HEAD":
                    pa = pa + np.array([0.0, -0.04, 0.0], dtype=np.float32)
                    pb = pa
                d = _point_to_segment_dist(pix_3d, pa, pb)
                nd = d / rad
                better = (nd < roi_best_nd) & (nd < max_norm_thresh)
                roi_best_nd[better] = nd[better]
                roi_best_pid[better] = pid

        # Commit actor's pixels
        hit = roi_best_pid > 0
        if np.any(hit):
            hy = ys[hit] + y1
            hx = xs[hit] + x1
            hnd = roi_best_nd[hit]
            hpid = roi_best_pid[hit]
            take = hnd < best_part_norm_d[hy, hx]
            part_mask[hy[take], hx[take]] = hpid[take]
            best_part_norm_d[hy[take], hx[take]] = hnd[take]
            if not have_exact_inst:
                # Populate clean 3D-capsule dynamic person mask!
                take_i = gz[hit] < best_inst_d[hy, hx]
                out_inst[hy[take_i], hx[take_i]] = cid
                best_inst_d[hy[take_i], hx[take_i]] = gz[hit][take_i]

    # Reinforce exact derived L/R hands cleanly inside part_mask
    if hand_mask is not None and np.any(hand_mask > 0):
        part_mask[(hand_mask > 0) & (hand_mask % 2 == 1)] = 5
        part_mask[(hand_mask > 0) & (hand_mask % 2 == 0)] = 8

    # Level 4: Object / Handheld Weapon Tight Oriented 3D-OBB + Metric-Depth Masking!
    obj_mask = np.zeros((h, w), dtype=np.uint8)
    if objects and w2v is not None:
        R_wc_flip = np.diag([1.0, -1.0, -1.0, 1.0]) @ w2v.T
        T_wc = np.linalg.inv(R_wc_flip)
        for oi, obj in enumerate(objects, start=1):
            wp = obj.get("world_pos")
            if not wp:
                continue
            wp_arr = np.asarray(wp, dtype=np.float64)
            p_cam = np.array([wp[0], wp[1], wp[2], 1.0], dtype=np.float64) @ w2v
            if p_cam[2] >= -0.05:
                continue
            oc = np.array([p_cam[0], -p_cam[1], -p_cam[2]], dtype=np.float32)
            u_c = oc[0] * fx / oc[2] + cx
            v_c = oc[1] * fy / oc[2] + cy
            obb_min = obj.get("obb_min_local")
            obb_max = obj.get("obb_max_local")
            have_exact_obb = False
            R_obj = None
            if obb_min and obb_max:
                mn = np.asarray(obb_min, dtype=np.float64)
                mx = np.asarray(obb_max, dtype=np.float64)
                ext = np.maximum(np.abs(mn), np.abs(mx))
                rad_m = float(np.clip(np.linalg.norm(ext) * 1.12, 0.06, 0.75))
                rv, fv, uv = obj.get("right_vec"), obj.get("forward_vec"), obj.get("up_vec")
                if rv and fv and uv:
                    R_obj = np.stack([rv, fv, uv], axis=1).astype(np.float64)
                    have_exact_obb = True
                elif obj.get("rot_rad"):
                    rx, ry, rz = obj["rot_rad"]
                    cx0, sx0 = np.cos(rx), np.sin(rx)
                    cy0, sy0 = np.cos(ry), np.sin(ry)
                    cz0, sz0 = np.cos(rz), np.sin(rz)
                    Rz = np.array([[cz0, -sz0, 0], [sz0, cz0, 0], [0, 0, 1]], dtype=np.float64)
                    Rx = np.array([[1, 0, 0], [0, cx0, -sx0], [0, sx0, cx0]], dtype=np.float64)
                    Ry = np.array([[cy0, 0, sy0], [0, 1, 0], [-sy0, 0, cy0]], dtype=np.float64)
                    R_obj = Rz @ Rx @ Ry
                    have_exact_obb = True
            else:
                rad_m = 0.16
            obj["cam_3d"] = [round(float(p_cam[0]), 4), round(float(p_cam[1]), 4), round(float(p_cam[2]), 4)]
            obj["pixel_2d"] = [round(float(u_c), 2), round(float(v_c), 2)]
            obj["est_radius_m"] = round(rad_m, 3)

            pad_px = int(np.clip(rad_m * fx / max(oc[2], 0.20), 28, 360))
            ox1 = max(0, int(u_c - pad_px))
            oy1 = max(0, int(v_c - pad_px))
            ox2 = min(w, int(u_c + pad_px))
            oy2 = min(h, int(v_c + pad_px))
            if ox2 <= ox1 or oy2 <= oy1:
                continue

            roi_d = depth_m[oy1:oy2, ox1:ox2]
            ys, xs = np.nonzero((roi_d > 0.08) & (roi_d < 20.0))
            if ys.size == 0:
                continue
            gx = (xs + ox1).astype(np.float32)
            gy = (ys + oy1).astype(np.float32)
            gz = roi_d[ys, xs].astype(np.float32)
            p3 = np.stack([(gx - cx) * gz / fx, (gy - cy) * gz / fy, gz], axis=-1)

            if have_exact_obb and R_obj is not None:
                p_cam_h = np.concatenate([p3.astype(np.float64), np.ones((len(p3), 1), dtype=np.float64)], axis=1)
                p_world = (T_wc @ p_cam_h.T).T[:, :3]
                p_local = (R_obj.T @ (p_world - wp_arr).T).T
                pad_m = 0.018
                in_obj = (
                    (p_local[:, 0] >= mn[0] - pad_m) & (p_local[:, 0] <= mx[0] + pad_m) &
                    (p_local[:, 1] >= mn[1] - pad_m) & (p_local[:, 1] <= mx[1] + pad_m) &
                    (p_local[:, 2] >= mn[2] - pad_m) & (p_local[:, 2] <= mx[2] + pad_m)
                )
                dist_obj = np.linalg.norm(p3 - oc[None, :], axis=-1)
            else:
                dist_obj = np.linalg.norm(p3 - oc[None, :], axis=-1)
                in_obj = dist_obj < rad_m

            if np.any(in_obj):
                oy = ys[in_obj] + oy1
                ox = xs[in_obj] + ox1
                # Recover gripped non-skin pixels inside exact OBB while protecting finger skin!
                if skin_u8 is not None:
                    non_skin = skin_u8[oy, ox] < 12
                else:
                    non_skin = np.ones(len(oy), dtype=bool)
                if have_exact_obb:
                    not_body = non_skin & ((part_mask[oy, ox] == 0) | (part_mask[oy, ox] == 5) | (part_mask[oy, ox] == 8))
                else:
                    not_body = non_skin & ((part_mask[oy, ox] == 0) | (dist_obj[in_obj] < rad_m * 0.65))
                    if hand_mask is not None:
                        not_body = not_body & (hand_mask[oy, ox] == 0)
                fy_o, fx_o = oy[not_body], ox[not_body]
                if fx_o.size >= 15:
                    obj_mask[fy_o, fx_o] = min(255, oi)
                    obj["mask_pixel_count"] = int(fx_o.size)
                    obj["mask_bbox_xyxy"] = [int(fx_o.min()), int(fy_o.min()), int(fx_o.max()), int(fy_o.max())]

    return part_mask, out_inst, obj_mask


def colorize_hierarchical_mask(part_mask: np.ndarray, obj_mask: np.ndarray = None) -> np.ndarray:
    h, w = part_mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = PART_PALETTE[0]
    for pid in np.unique(part_mask):
        if pid == 0:
            continue
        out[part_mask == pid] = PART_PALETTE.get(int(pid), (180, 180, 180))
    if obj_mask is not None and np.any(obj_mask > 0):
        out[obj_mask > 0] = PART_PALETTE[20]
    return out


def export_3d_surface_ply(
    ply_path: Path,
    rgb: np.ndarray,
    depth_m: np.ndarray,
    normals: np.ndarray,
    inst_mask: np.ndarray,
    obj_mask: np.ndarray,
    K: list,
    stride: int = 3,
) -> int:
    """Export foreground humans + interacted objects as a real colored 3D metric PLY mesh/pointcloud."""
    if depth_m is None or K is None or rgb is None:
        return 0
    fg = np.zeros(depth_m.shape, dtype=bool)
    if inst_mask is not None:
        fg |= (inst_mask > 0)
    if obj_mask is not None:
        fg |= (obj_mask > 0)
    fg &= (depth_m > 0.15) & (depth_m < 20.0)
    # Subsample grid cleanly for lightweight fast I/O (~10-25k oriented 3D points per frame)
    sub = np.zeros_like(fg)
    sub[::stride, ::stride] = True
    fg &= sub
    ys, xs = np.nonzero(fg)
    if ys.size < 50:
        return 0

    fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
    z = depth_m[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - cx) * z / fx
    y = -(ys.astype(np.float32) - cy) * z / fy  # +Y up for clean viewing in Blender/MeshLab
    z_out = -z

    cols = rgb[ys, xs]
    if normals is not None:
        ns = np.nan_to_num(normals[ys, xs, :3].astype(np.float32), nan=0.0)
    else:
        ns = np.zeros((ys.size, 3), dtype=np.float32)

    ply_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {ys.size}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    buf = np.empty(ys.size, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = x, y, z_out
    buf["nx"], buf["ny"], buf["nz"] = ns[:, 0], ns[:, 1], ns[:, 2]
    buf["r"], buf["g"], buf["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(ply_path, "wb") as f:
        f.write(header)
        f.write(buf.tobytes())
    return int(ys.size)


def mine_episode_intent_segments(seq_out_dir: Path) -> dict:
    """Mine atomic temporal intent/sub-action/control/contact segments from per-frame annotations."""
    ann_dir = seq_out_dir / "annotations"
    if not ann_dir.exists():
        return {}
    files = sorted(ann_dir.glob("*.json"))
    if not files:
        return {}

    timeline = []
    for fi, fp in enumerate(files):
        a = json.loads(fp.read_text(encoding="utf-8"))
        hero = next((x for x in a.get("actors", []) if int(x.get("instance_id", 0)) == 1), None)
        st = (hero or {}).get("state", {}) if hero else {}
        objs = a.get("objects", [])
        held = [o for o in objs if int(o.get("owner_actor_id", 0)) == 1]

        # Derive fine-grained atomic phase from live engine state + explicit intent tags
        phase = st.get("sub_phase") or a.get("action") or "idle"
        if st.get("is_reloading"):
            phase = "reload_magazine"
        elif st.get("is_shooting"):
            phase = "fire_weapon"
        elif st.get("is_melee"):
            phase = "melee_strike"
        elif st.get("is_aiming"):
            phase = "aim_weapon"

        timeline.append({
            "frame_idx": fi,
            "frame_id": a["frame_id"],
            "intent": st.get("intent") or a.get("action") or "interaction",
            "task": st.get("task") or a.get("sequence"),
            "phase": phase,
            "control_cmd": st.get("control_cmd") or phase,
            "is_reloading": bool(st.get("is_reloading")),
            "is_shooting": bool(st.get("is_shooting")),
            "is_melee": bool(st.get("is_melee")),
            "ammo_rounds": st.get("ammo_rounds"),
            "held_objects": [o.get("model_name") for o in held],
            "num_actors": len([x for x in a.get("actors", []) if int(x.get("instance_id", 0)) < 100]),
            "num_objects": len(objs),
        })

    # Merge consecutive frames with identical (intent, phase) into clean atomic temporal intervals
    segments = []
    for row in timeline:
        if segments and segments[-1]["phase"] == row["phase"] and segments[-1]["intent"] == row["intent"]:
            segments[-1]["end_frame"] = row["frame_idx"]
            segments[-1]["duration_frames"] += 1
        else:
            segments.append({
                "segment_id": len(segments) + 1,
                "intent": row["intent"],
                "task": row["task"],
                "phase": row["phase"],
                "control_cmd": row["control_cmd"],
                "start_frame": row["frame_idx"],
                "end_frame": row["frame_idx"],
                "duration_frames": 1,
                "held_objects": row["held_objects"],
            })

    out = {
        "sequence": seq_out_dir.name,
        "total_frames": len(timeline),
        "num_segments": len(segments),
        "segments": segments,
        "frame_timeline": timeline,
    }
    (seq_out_dir / "episode_segments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
