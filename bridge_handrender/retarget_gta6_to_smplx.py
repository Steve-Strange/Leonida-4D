"""Retarget GTA VI 58-joint 3D skeleton sequences to SMPL-X upper-body + MANO hand kinematics.

Supports:
  1. GTA6-MV-Bench annotation directories (`annotations/dyn_f*.json` with multi-actor `actors[]` + `role`).
  2. Exported motion NPZs (`smplx_motion_export/*.npz` with `world_xyz_m`, `bone_names`, `valid_mask`).
  3. Generic single/per-frame skeleton JSON files + `--synthetic-demo` self-test.

Automatically detects GTA VI RAGE hand bone topology (`FINGER{1..4}0` metacarpal base at ~3cm from wrist
vs `FINGER{1..4}1` MCP knuckle at ~9.5cm and `FINGER{1..4}2` PIP at ~13cm) and maps accurately to SMPL-X
body + 30 hand joints with biomechanical DIP flexion coupling.

Produces HandRender-native .npz files matching `smplx_body_motion.py` exact schemas:
  - smplx_body.npz  (`vertices_m`, `gender`, `head_center_m`, `torso_center_m`, `shoulder_m`, `elbow_m`, `betas`, ...)
  - source_mano.npz (`joints_source_m`, `source_hand_pose`, `source_transl_m`, `source_betas`, ...)
  - motion.npz      (`hand_vertices_m`, `hand_valid`, `frame_valid`, `object_to_world`, ...)
And renders a real multi-view SAPIEN Vulkan RT verification preview + exact L/R hand masks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch
import trimesh

HANDRENDER_ROOT = Path("./third_party/handrender")
sys.path.insert(0, str(HANDRENDER_ROOT))
from smplx_body_motion import (
    LEFT_J21_SPEC,
    R_W_FROM_S_NP,
    RIGHT_J21_SPEC,
    SMALL_OBJECTS,
    SAM3_ROOT,
    SOURCE_JOINT_NAMES,
    _extract_j21,
    _hand_sdf_stats,
    load_smplx,
    load_topology,
)

from common_sapien import (
    SEMANTIC_PALETTE,
    StandaloneSapienRenderer,
    draw_label_bar,
    make_orbit_camera,
    project_points,
    render_mask_overlay,
    tonemap_agx_batch,
)

# Exact GTA VI RAGE body bone aliases -> SMPL-X joint index (0..21)
BODY_BONE_ALIASES: dict[int, tuple[str, ...]] = {
    0:  ("skel_pelvis", "pelvis", "skel_root", "hips"),
    1:  ("skel_l_thigh", "l_thigh", "left_thigh", "left_hip"),
    2:  ("skel_r_thigh", "r_thigh", "right_thigh", "right_hip"),
    3:  ("skel_spine2", "skel_spine1", "skel_spine0", "spine2", "spine1"),
    4:  ("skel_l_calf", "l_calf", "left_calf", "left_knee"),
    5:  ("skel_r_calf", "r_calf", "right_calf", "right_knee"),
    6:  ("skel_spine4", "skel_spine3", "spine4", "spine3"),
    7:  ("skel_l_foot", "l_foot", "left_foot", "left_ankle"),
    8:  ("skel_r_foot", "r_foot", "right_foot", "right_ankle"),
    9:  ("skel_spine5", "skel_spine4", "skel_spine3", "spine5"),
    12: ("skel_neck0", "skel_neck_0", "skel_neck1", "skel_neck_1", "skel_neck", "neck0", "neck"),
    13: ("skel_l_clavicle", "l_clavicle", "left_clavicle", "left_collar"),
    14: ("skel_r_clavicle", "r_clavicle", "right_clavicle", "right_collar"),
    15: ("skel_head", "head"),
    16: ("skel_l_upperarm", "l_upperarm", "left_upperarm", "left_shoulder"),
    17: ("skel_r_upperarm", "r_upperarm", "right_upperarm", "right_shoulder"),
    18: ("skel_l_forearm", "l_forearm", "left_forearm", "left_elbow"),
    19: ("skel_r_forearm", "r_forearm", "right_forearm", "right_elbow"),
    20: ("skel_l_hand", "l_hand", "left_hand", "left_wrist"),
    21: ("skel_r_hand", "r_hand", "right_hand", "right_wrist"),
}

# Standard MCP-first mapping: (side, digit 0=thumb..4=pinky, phalanx 0..2) -> SMPL-X 25..54
MCP_FIRST_FINGER_TO_SMPLX: dict[tuple[str, int, int], int] = {
    ("l", 1, 0): 25, ("l", 1, 1): 26, ("l", 1, 2): 27,  # Index
    ("l", 2, 0): 28, ("l", 2, 1): 29, ("l", 2, 2): 30,  # Middle
    ("l", 4, 0): 31, ("l", 4, 1): 32, ("l", 4, 2): 33,  # Pinky
    ("l", 3, 0): 34, ("l", 3, 1): 35, ("l", 3, 2): 36,  # Ring
    ("l", 0, 0): 37, ("l", 0, 1): 38, ("l", 0, 2): 39,  # Thumb
    ("r", 1, 0): 40, ("r", 1, 1): 41, ("r", 1, 2): 42,  # Index
    ("r", 2, 0): 43, ("r", 2, 1): 44, ("r", 2, 2): 45,  # Middle
    ("r", 4, 0): 46, ("r", 4, 1): 47, ("r", 4, 2): 48,  # Pinky
    ("r", 3, 0): 49, ("r", 3, 1): 50, ("r", 3, 2): 51,  # Ring
    ("r", 0, 0): 52, ("r", 0, 1): 53, ("r", 0, 2): 54,  # Thumb
}

# Real GTA VI RAGE mapping where FINGER{1..4}0 is the metacarpal base (~2.5-3.0cm from wrist),
# FINGER{1..4}1 is MCP knuckle (~9-10cm), and FINGER{1..4}2 is PIP (~11-14cm);
# Thumb FINGER00/01/02 maps directly to CMC/MCP/IP (37/38/39 & 52/53/54).
RAGE_METACARPAL_FINGER_TO_SMPLX: dict[tuple[str, int, int], int] = {
    # Thumb: all 3 joints match SMPL-X CMC/MCP/IP
    ("l", 0, 0): 37, ("l", 0, 1): 38, ("l", 0, 2): 39,
    ("r", 0, 0): 52, ("r", 0, 1): 53, ("r", 0, 2): 54,
    # Index/Middle/Ring/Pinky: FINGERd1 -> SMPL-X MCP, FINGERd2 -> SMPL-X PIP
    ("l", 1, 1): 25, ("l", 1, 2): 26,
    ("l", 2, 1): 28, ("l", 2, 2): 29,
    ("l", 4, 1): 31, ("l", 4, 2): 32,
    ("l", 3, 1): 34, ("l", 3, 2): 35,
    ("r", 1, 1): 40, ("r", 1, 2): 41,
    ("r", 2, 1): 43, ("r", 2, 2): 44,
    ("r", 4, 1): 46, ("r", 4, 2): 47,
    ("r", 3, 1): 49, ("r", 3, 2): 50,
}

BODY_BONE_EDGES = (
    (0, 12), (12, 15),
    (13, 16), (16, 18), (18, 20),
    (14, 17), (17, 19), (19, 21),
    (0, 1), (1, 4), (4, 7),
    (0, 2), (2, 5), (5, 8),
)
LEFT_FINGER_EDGES = (
    (20, 37), (37, 38), (38, 39),  # Thumb
    (20, 25), (25, 26), (26, 27),  # Index
    (20, 28), (28, 29), (29, 30),  # Middle
    (20, 34), (34, 35), (35, 36),  # Ring
    (20, 31), (31, 32), (32, 33),  # Pinky
)
RIGHT_FINGER_EDGES = (
    (21, 52), (52, 53), (53, 54),  # Thumb
    (21, 40), (40, 41), (41, 42),  # Index
    (21, 43), (43, 44), (44, 45),  # Middle
    (21, 49), (49, 50), (50, 51),  # Ring
    (21, 46), (46, 47), (47, 48),  # Pinky
)


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", name.strip().lower())


def _extract_vec3(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, dict):
        if all(k in val for k in ("x", "y", "z")):
            return np.array([float(val["x"]), float(val["y"]), float(val["z"])], dtype=np.float64)
        return None
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
    return None


def _select_actor(frame_obj: Any, actor_role: str | None, actor_index: int) -> tuple[Any, dict[str, Any]]:
    """Select target actor inside a GTA6-MV-Bench multi-actor frame JSON (or pass through single-actor JSON)."""
    actor_meta: dict[str, Any] = {}
    if isinstance(frame_obj, dict) and isinstance(frame_obj.get("actors"), list) and frame_obj["actors"]:
        actors = frame_obj["actors"]
        chosen = None
        if actor_role:
            for a in actors:
                if str(a.get("role", "")).lower() == actor_role.lower():
                    chosen = a
                    break
        if chosen is None:
            idx = int(np.clip(actor_index, 0, len(actors) - 1))
            chosen = actors[idx]
        actor_meta = {
            "role": chosen.get("role"),
            "model_name": chosen.get("model_name"),
            "instance_id": chosen.get("instance_id"),
            "sequence": frame_obj.get("sequence"),
            "action": frame_obj.get("action"),
            "scene_tag": frame_obj.get("scene_tag"),
            "lighting_tag": frame_obj.get("lighting_tag"),
        }
        return chosen, actor_meta
    return frame_obj, actor_meta


def _extract_bone_dict(actor_obj: Any) -> dict[str, dict[str, Any]]:
    """Extract normalized bone_name -> {world: (3,), local_rot} from any actor/frame dict."""
    if isinstance(actor_obj, dict):
        for container_key in ("bones", "joints", "skeleton", "skel", "nodes"):
            if container_key in actor_obj:
                actor_obj = actor_obj[container_key]
                break
    out: dict[str, dict[str, Any]] = {}
    if isinstance(actor_obj, dict):
        for k, v in actor_obj.items():
            if isinstance(v, dict):
                w = _extract_vec3(v.get("world") or v.get("pos") or v.get("position") or v.get("world_pos") or v)
                if w is not None and np.isfinite(w).all():
                    out[_norm_key(k)] = {"world": w, "local_rot": v.get("local_rot")}
            else:
                w = _extract_vec3(v)
                if w is not None and np.isfinite(w).all():
                    out[_norm_key(k)] = {"world": w, "local_rot": None}
    elif isinstance(actor_obj, list):
        for item in actor_obj:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("bone") or item.get("joint")
            if not name:
                continue
            w = _extract_vec3(item.get("world") or item.get("pos") or item.get("position") or item.get("world_pos"))
            if w is not None and np.isfinite(w).all():
                out[_norm_key(str(name))] = {"world": w, "local_rot": item.get("local_rot")}
    return out


def _finger_aliases_for(side: str, digit: int, phalanx: int) -> tuple[str, ...]:
    long_side = "left" if side == "l" else "right"
    return (
        f"skel_{side}_finger{digit}{phalanx}",
        f"{side}_finger{digit}{phalanx}",
        f"skel_{side}_finger_{digit}{phalanx}",
        f"{long_side}_finger{digit}{phalanx}",
    )


def _map_bone_dicts_to_smplx55(
    frame_bdicts: list[dict[str, dict[str, Any]]],
    source_files: list[str],
    actor_meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    T = len(frame_bdicts)
    # Detect whether non-thumb FINGER10 is metacarpal base (~3cm from wrist, real GTA VI RAGE rig)
    # or MCP knuckle (~9-10cm from wrist, MCP-first rig).
    w_to_f10_dists = []
    for bd in frame_bdicts:
        wh = next((bd[a]["world"] for a in BODY_BONE_ALIASES[20] if a in bd), None)
        f10 = next((bd[a]["world"] for a in _finger_aliases_for("l", 1, 0) if a in bd), None)
        if wh is not None and f10 is not None:
            w_to_f10_dists.append(float(np.linalg.norm(f10 - wh)))
    med_w_f10 = float(np.median(w_to_f10_dists)) if w_to_f10_dists else 0.09
    rage_metacarpal_mode = med_w_f10 < 0.055
    finger_map = RAGE_METACARPAL_FINGER_TO_SMPLX if rage_metacarpal_mode else MCP_FIRST_FINGER_TO_SMPLX

    finger_aliases: dict[int, tuple[str, ...]] = {
        s_idx: _finger_aliases_for(side, d, p) for (side, d, p), s_idx in finger_map.items()
    }
    all_aliases = {**BODY_BONE_ALIASES, **finger_aliases}

    joints = np.zeros((T, 55, 3), dtype=np.float64)
    mask = np.zeros((T, 55), dtype=bool)
    matched_map: dict[int, str] = {}
    all_seen_bones: set[str] = set()

    for t_idx, bdict in enumerate(frame_bdicts):
        all_seen_bones.update(bdict.keys())
        for s_idx, aliases in all_aliases.items():
            for a in aliases:
                if a in bdict:
                    joints[t_idx, s_idx] = bdict[a]["world"]
                    mask[t_idx, s_idx] = True
                    matched_map[s_idx] = a
                    break

    if not (mask[:, 16].all() and mask[:, 17].all() and mask[:, 20].all() and mask[:, 21].all()):
        raise ValueError(f"Missing required upper-body joints (UpperArm/Hand). Matched SMPL-X indices: {sorted(matched_map.keys())}")

    meta = dict(
        num_frames=T,
        source_files=source_files[:6],
        actor_meta=actor_meta,
        finger_rig_mode="rage_metacarpal_base" if rage_metacarpal_mode else "mcp_first",
        median_wrist_to_finger10_cm=round(med_w_f10 * 100.0, 2),
        total_unique_source_bones=len(all_seen_bones),
        matched_smplx_joints=len(matched_map),
        matched_finger_joints=sum(1 for k in matched_map if k >= 25),
        matched_map={str(k): v for k, v in sorted(matched_map.items())},
    )
    return joints, mask, [matched_map.get(i, "") for i in range(55)], meta


def load_gta6_skeleton_sequence(
    path: Path,
    actor_role: str = "protagonist",
    actor_index: int = 0,
    glob_pattern: str | None = None,
    max_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Load GTA VI skeleton sequence from annotation dir, exported NPZ, or JSON file."""
    # Case 1: smplx_motion_export/*.npz format
    if path.is_file() and path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            bnames = [str(x) for x in z["bone_names"].tolist()]
            xyz = z["world_xyz_m"].astype(np.float64)
            vmask = z["valid_mask"].astype(bool) if "valid_mask" in z.files else np.ones(xyz.shape[:2], dtype=bool)
            actor_meta = {
                "sequence": str(z["sequence"].item()) if "sequence" in z.files else path.stem,
                "role": str(z["role"].item()) if "role" in z.files else actor_role,
            }
        T = len(xyz) if not max_frames else min(len(xyz), max_frames)
        frame_bdicts = []
        for t in range(T):
            bd = {}
            for bi, bn in enumerate(bnames):
                if vmask[t, bi] and np.isfinite(xyz[t, bi]).all():
                    bd[_norm_key(bn)] = {"world": xyz[t, bi], "local_rot": None}
            frame_bdicts.append(bd)
        return _map_bone_dicts_to_smplx55(frame_bdicts, [f"{path.name}#{i}" for i in range(T)], actor_meta)

    # Case 2: Directory of per-frame JSON files (auto-prefer dyn_f*.json if present!)
    raw_frames: list[Any] = []
    frame_files: list[str] = []
    if path.is_dir():
        if glob_pattern:
            json_files = sorted(p for p in path.glob(glob_pattern) if p.is_file())
        else:
            dyn_files = sorted(p for p in path.glob("dyn_f*.json") if p.is_file())
            json_files = dyn_files if dyn_files else sorted(p for p in path.glob("*.json") if p.is_file())
        if not json_files:
            raise FileNotFoundError(f"No matching skeleton JSON files in {path}")
        if max_frames:
            json_files = json_files[:max_frames]
        for jf in json_files:
            raw_frames.append(json.loads(jf.read_text()))
            frame_files.append(jf.name)
    elif path.is_file():
        data = json.loads(path.read_text())
        if isinstance(data, list):
            raw_frames = data
        elif isinstance(data, dict) and isinstance(data.get("frames"), list):
            raw_frames = data["frames"]
        else:
            raw_frames = [data]
        if max_frames:
            raw_frames = raw_frames[:max_frames]
        frame_files = [f"{path.name}#{i}" for i in range(len(raw_frames))]
    else:
        raise FileNotFoundError(f"Skeleton input path not found: {path}")

    frame_bdicts = []
    actor_meta_first: dict[str, Any] = {}
    for idx, rf in enumerate(raw_frames):
        actor_obj, ameta = _select_actor(rf, actor_role=actor_role, actor_index=actor_index)
        if idx == 0:
            actor_meta_first = ameta
        frame_bdicts.append(_extract_bone_dict(actor_obj))

    return _map_bone_dicts_to_smplx55(frame_bdicts, frame_files, actor_meta_first)


def canonicalize_to_handrender_world(
    joints_raw: np.ndarray,
    mask: np.ndarray,
    place_mode: str = "canonical",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Transform arbitrary GTA world (+Z up) skeleton into HandRender canonical frame (+X right, +Y forward, +Z up)."""
    l_arm_len = float(np.median(
        np.linalg.norm(joints_raw[:, 18] - joints_raw[:, 16], axis=-1)
        + np.linalg.norm(joints_raw[:, 20] - joints_raw[:, 18], axis=-1)
    ))
    unit_scale = 1.0
    if l_arm_len > 200.0:
        unit_scale = 0.001
    elif l_arm_len > 20.0:
        unit_scale = 0.01
    pts = joints_raw * unit_scale

    # Align frame-0 (or median) horizontal shoulder axis to +X right so subject starts facing +Y forward
    sh_vec = pts[:, 17] - pts[:, 16]
    sh_xy = sh_vec[0, :2] if np.linalg.norm(sh_vec[0, :2]) > 1e-4 else np.median(sh_vec[:, :2], axis=0)
    if np.linalg.norm(sh_xy) < 1e-4:
        sh_xy = np.array([1.0, 0.0])
    x_right = np.array([sh_xy[0], sh_xy[1], 0.0], dtype=np.float64)
    x_right /= np.linalg.norm(x_right)
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_fwd = np.cross(z_up, x_right)
    y_fwd /= np.linalg.norm(y_fwd)
    R_canon = np.vstack([x_right, y_fwd, z_up])

    sh_mid_raw = 0.5 * (pts[:, 16] + pts[:, 17])
    pivot_raw = sh_mid_raw[0].copy()
    pts_rot = (pts - pivot_raw[None, None, :]) @ R_canon.T

    if place_mode == "tabletop":
        sh_med = np.median(0.5 * (pts_rot[:, 16] + pts_rot[:, 17]), axis=0)
        offset = np.array([-sh_med[0], -0.44 - sh_med[1], 0.40 - sh_med[2]], dtype=np.float64)
    else:
        # Standing canonical: feet at z ~ 0.0, frame-0 pelvis centered at x=0, y=0
        foot_z = float(min(pts_rot[:, 7, 2].min(), pts_rot[:, 8, 2].min())) if (mask[:, 7].all() and mask[:, 8].all()) else float(pts_rot[:, 0, 2].min() - 0.95)
        pelv0 = pts_rot[0, 0] if mask[0, 0] else 0.5 * (pts_rot[0, 16] + pts_rot[0, 17])
        offset = np.array([-pelv0[0], -pelv0[1], -foot_z + 0.04], dtype=np.float64)

    pts_world = pts_rot + offset[None, None, :]
    xform_info = dict(
        unit_scale=unit_scale,
        detected_arm_len_m=round(l_arm_len * unit_scale, 4),
        R_canon=R_canon.tolist(),
        pivot_raw=pivot_raw.tolist(),
        world_offset=offset.tolist(),
        place_mode=place_mode,
    )
    return pts_world, xform_info


def _bone_dir_loss(j_pred: torch.Tensor, j_tgt: torch.Tensor, edges: list[tuple[int, int]]) -> torch.Tensor:
    if not edges:
        return torch.tensor(0.0, device=j_pred.device)
    p_idx = [a for a, _ in edges]
    c_idx = [b for _, b in edges]
    v_pred = j_pred[:, c_idx] - j_pred[:, p_idx]
    v_tgt = j_tgt[:, c_idx] - j_tgt[:, p_idx]
    u_pred = v_pred / v_pred.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    u_tgt = v_tgt / v_tgt.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    return (1.0 - (u_pred * u_tgt).sum(dim=-1)).mean()


def _palm_frame_loss(j_pred: torch.Tensor, j_tgt: torch.Tensor, w: int, idx_mcp: int, mid_mcp: int, pnk_mcp: int) -> torch.Tensor:
    """Match palm forward axis and palm normal so wrist pronation/flexion locks unambiguously."""
    f_p = j_pred[:, mid_mcp] - j_pred[:, w]
    f_t = j_tgt[:, mid_mcp] - j_tgt[:, w]
    f_p = f_p / f_p.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    f_t = f_t / f_t.norm(dim=-1, keepdim=True).clamp(min=1e-5)

    n_p = torch.cross(j_pred[:, idx_mcp] - j_pred[:, w], j_pred[:, pnk_mcp] - j_pred[:, w], dim=-1)
    n_t = torch.cross(j_tgt[:, idx_mcp] - j_tgt[:, w], j_tgt[:, pnk_mcp] - j_tgt[:, w], dim=-1)
    n_p = n_p / n_p.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    n_t = n_t / n_t.norm(dim=-1, keepdim=True).clamp(min=1e-5)
    return (1.0 - (f_p * f_t).sum(dim=-1)).mean() + (1.0 - (n_p * n_t).sum(dim=-1)).mean()


def retarget_to_smplx(
    target_j55: np.ndarray,
    mask_j55: np.ndarray,
    gender: str = "neutral",
    steps_body: int = 150,
    steps_hands: int = 150,
    fit_betas: bool = True,
    rage_metacarpal_mode: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Two-stage differentiable PyTorch IK fit: GTA VI matched joints -> SMPL-X + MANO."""
    T = target_j55.shape[0]
    model = load_smplx(gender)
    R_ws = torch.as_tensor(R_W_FROM_S_NP, dtype=torch.float32)
    tgt = torch.as_tensor(target_j55, dtype=torch.float32)

    valid_all = mask_j55.all(axis=0)
    body_ids = [i for i in range(22) if valid_all[i]]
    l_fids = [i for i in range(25, 40) if valid_all[i]]
    r_fids = [i for i in range(40, 55) if valid_all[i]]

    # Gentle weights on posterior-column spine internals (RAGE SPINE0..5 sit ~6cm posterior to SMPL-X chest-center spine1..3);
    # strong weights on pelvis, neck, head, clavicles, shoulders, elbows, wrists & legs!
    body_w = np.ones(22, dtype=np.float32)
    body_w[0] = 2.6
    for si in (3, 6, 9):
        body_w[si] = 0.05
    body_w[12] = 2.8
    for ci in (13, 14):
        body_w[ci] = 1.8
    body_w[15] = 2.4
    for hi in (16, 17, 18, 19):
        body_w[hi] = 4.2
    for wi in (20, 21):
        body_w[wi] = 6.0
    for li in (1, 2, 4, 5, 7, 8):
        body_w[li] = 1.8
    body_w_t = torch.as_tensor(body_w[body_ids], dtype=torch.float32)[None, :, None]

    active_body_edges = [(a, b) for (a, b) in BODY_BONE_EDGES if valid_all[a] and valid_all[b]]
    active_lf_edges = [(a, b) for (a, b) in LEFT_FINGER_EDGES if valid_all[a] and valid_all[b]]
    active_rf_edges = [(a, b) for (a, b) in RIGHT_FINGER_EDGES if valid_all[a] and valid_all[b]]
    has_l_palm = all(valid_all[k] for k in (20, 25, 28, 31))
    has_r_palm = all(valid_all[k] for k in (21, 40, 43, 46))

    # Per-frame analytical yaw initialization around SMPL-X +Y (= World +Z) so fighters turning 180 deg never trap in local minima!
    sh_xy = target_j55[:, 17, :2] - target_j55[:, 16, :2]
    yaws = np.unwrap(np.arctan2(sh_xy[:, 1], sh_xy[:, 0])).astype(np.float32)
    init_go = np.zeros((T, 3), dtype=np.float32)
    init_go[:, 1] = yaws

    with torch.no_grad():
        out0 = model()
        j0_w = (out0.joints[0, :55] @ R_ws.T).numpy()
    if valid_all[0]:
        init_transl = (target_j55[:, 0] - j0_w[0]).astype(np.float32)
    else:
        sh0 = 0.5 * (j0_w[16] + j0_w[17])
        sh_t = 0.5 * (target_j55[:, 16] + target_j55[:, 17])
        init_transl = (sh_t - sh0).astype(np.float32)

    betas = torch.nn.Parameter(torch.zeros((10,), dtype=torch.float32), requires_grad=fit_betas)
    global_orient = torch.nn.Parameter(torch.as_tensor(init_go, dtype=torch.float32))
    transl_w = torch.nn.Parameter(torch.as_tensor(init_transl, dtype=torch.float32))
    body_pose = torch.nn.Parameter(torch.zeros((T, 21, 3), dtype=torch.float32))
    lhand_pose = torch.nn.Parameter(torch.zeros((T, 15, 3), dtype=torch.float32))
    rhand_pose = torch.nn.Parameter(torch.zeros((T, 15, 3), dtype=torch.float32))
    z3 = torch.zeros((T, 3), dtype=torch.float32)
    z10 = torch.zeros((T, 10), dtype=torch.float32)

    with torch.no_grad():
        body_pose[:, 15] = torch.tensor([0.10, 0.15, -0.75])
        body_pose[:, 16] = torch.tensor([0.10, -0.15, +0.75])
        body_pose[:, 17] = torch.tensor([0.0, -0.45, 0.0])
        body_pose[:, 18] = torch.tensor([0.0, +0.45, 0.0])

    def _forward():
        out = model(
            betas=betas[None].expand(T, -1),
            global_orient=global_orient,
            transl=z3,
            jaw_pose=z3,
            leye_pose=z3,
            reye_pose=z3,
            body_pose=body_pose.reshape(T, 63),
            left_hand_pose=lhand_pose.reshape(T, 45),
            right_hand_pose=rhand_pose.reshape(T, 45),
            expression=z10,
        )
        v_w = out.vertices @ R_ws.T + transl_w[:, None, :]
        j_w = out.joints[:, :55] @ R_ws.T + transl_w[:, None, :]
        return v_w, j_w

    # --- Stage A: Global + Full Body + Wrists + Palm Frame + Betas ---
    opt_a = torch.optim.Adam(
        [
            {"params": [transl_w, global_orient], "lr": 0.055},
            {"params": [body_pose], "lr": 0.075},
            {"params": [betas], "lr": 0.035},
        ]
    )
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps_body, eta_min=0.008)
    for _ in range(steps_body):
        opt_a.zero_grad()
        _, j_w = _forward()
        diff_b = j_w[:, body_ids] - tgt[:, body_ids]
        loss_pos = (diff_b.pow(2) * body_w_t).mean() * 220.0
        loss_dir = _bone_dir_loss(j_w, tgt, active_body_edges) * 20.0
        loss_palm = torch.tensor(0.0)
        if has_l_palm:
            loss_palm = loss_palm + _palm_frame_loss(j_w, tgt, 20, 25, 28, 31) * 7.5
        if has_r_palm:
            loss_palm = loss_palm + _palm_frame_loss(j_w, tgt, 21, 40, 43, 46) * 7.5
        loss_reg = (
            body_pose.pow(2).mean() * 0.08
            + body_pose[:, [2, 5, 8]].pow(2).mean() * 0.85
            + betas.pow(2).mean() * 0.08
            + torch.relu(betas.abs() - 2.6).pow(2).mean() * 12.0
            + (body_pose[:, [17, 18], 0].pow(2).mean() + body_pose[:, [17, 18], 2].pow(2).mean()) * 0.45
        )
        loss_sm = torch.tensor(0.0)
        if T >= 2:
            loss_sm = loss_sm + ((body_pose[1:] - body_pose[:-1]).pow(2).mean() + (global_orient[1:] - global_orient[:-1]).pow(2).mean()) * 2.2
        if T >= 3:
            loss_sm = loss_sm + (body_pose[2:] - 2 * body_pose[1:-1] + body_pose[:-2]).pow(2).mean() * 4.5
        loss = loss_pos + loss_dir + loss_palm + loss_reg + loss_sm
        loss.backward()
        opt_a.step()
        sched_a.step()

    # --- Stage B: Hand & Finger Articulation + Wrist Fine-Tune ---
    if l_fids or r_fids:
        with torch.no_grad():
            _, j_mid = _forward()
            scale_l = 1.0
            if active_lf_edges:
                d_s = torch.stack([(j_mid[:, b] - j_mid[:, a]).norm(dim=-1) for a, b in active_lf_edges]).mean().item()
                d_g = torch.stack([(tgt[:, b] - tgt[:, a]).norm(dim=-1) for a, b in active_lf_edges]).mean().item()
                scale_l = float(np.clip(d_s / max(d_g, 1e-4), 0.72, 1.38))
            scale_r = 1.0
            if active_rf_edges:
                d_s = torch.stack([(j_mid[:, b] - j_mid[:, a]).norm(dim=-1) for a, b in active_rf_edges]).mean().item()
                d_g = torch.stack([(tgt[:, b] - tgt[:, a]).norm(dim=-1) for a, b in active_rf_edges]).mean().item()
                scale_r = float(np.clip(d_s / max(d_g, 1e-4), 0.72, 1.38))

        opt_b = torch.optim.Adam(
            [
                {"params": [lhand_pose, rhand_pose], "lr": 0.085},
                {"params": [body_pose], "lr": 0.015},
            ]
        )
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps_hands, eta_min=0.005)
        # In SMPL-X 15-joint hand_pose order: Index(0,1,2), Middle(3,4,5), Pinky(6,7,8), Ring(9,10,11), Thumb(12,13,14)
        pip_idx = [1, 4, 7, 10]
        dip_idx = [2, 5, 8, 11]
        for _ in range(steps_hands):
            opt_b.zero_grad()
            _, j_w = _forward()
            loss_body = ((j_w[:, body_ids] - tgt[:, body_ids]).pow(2) * body_w_t).mean() * 140.0
            loss_bdir = _bone_dir_loss(j_w, tgt, active_body_edges) * 8.0
            loss_f_pos = torch.tensor(0.0)
            loss_f_dir = torch.tensor(0.0)
            if l_fids:
                rel_p = j_w[:, l_fids] - j_w[:, 20:21]
                rel_t = (tgt[:, l_fids] - tgt[:, 20:21]) * scale_l
                loss_f_pos = loss_f_pos + (rel_p - rel_t).pow(2).mean() * 950.0
                loss_f_dir = loss_f_dir + _bone_dir_loss(j_w, tgt, active_lf_edges) * 22.0
            if r_fids:
                rel_p = j_w[:, r_fids] - j_w[:, 21:22]
                rel_t = (tgt[:, r_fids] - tgt[:, 21:22]) * scale_r
                loss_f_pos = loss_f_pos + (rel_p - rel_t).pow(2).mean() * 950.0
                loss_f_dir = loss_f_dir + _bone_dir_loss(j_w, tgt, active_rf_edges) * 22.0
            loss_palm = torch.tensor(0.0)
            if has_l_palm:
                loss_palm = loss_palm + _palm_frame_loss(j_w, tgt, 20, 25, 28, 31) * 10.0
            if has_r_palm:
                loss_palm = loss_palm + _palm_frame_loss(j_w, tgt, 21, 40, 43, 46) * 10.0
            # Biomechanical DIP-PIP coupling for RAGE rig where FINGER{1..4}2 ends at PIP
            loss_dip = torch.tensor(0.0)
            if rage_metacarpal_mode:
                loss_dip = (
                    (lhand_pose[:, dip_idx] - 0.65 * lhand_pose[:, pip_idx].detach()).pow(2).mean()
                    + (rhand_pose[:, dip_idx] - 0.65 * rhand_pose[:, pip_idx].detach()).pow(2).mean()
                ) * 14.0
            loss_flim = (
                torch.relu(lhand_pose.abs() - 1.65).pow(2).mean()
                + torch.relu(rhand_pose.abs() - 1.65).pow(2).mean()
            ) * 20.0 + (lhand_pose.pow(2).mean() + rhand_pose.pow(2).mean()) * 0.03
            loss_fsm = torch.tensor(0.0)
            if T >= 2:
                loss_fsm = ((lhand_pose[1:] - lhand_pose[:-1]).pow(2).mean() + (rhand_pose[1:] - rhand_pose[:-1]).pow(2).mean()) * 2.0
            loss = loss_body + loss_bdir + loss_f_pos + loss_f_dir + loss_palm + loss_dip + loss_flim + loss_fsm
            loss.backward()
            opt_b.step()
            sched_b.step()

    with torch.no_grad():
        if T >= 6:
            for p in (body_pose, lhand_pose, rhand_pose):
                sm = gaussian_filter1d(p.detach().numpy(), sigma=0.45, axis=0)
                p.copy_(torch.as_tensor(sm, dtype=torch.float32))
        v_w, j_w = _forward()
        v_np = v_w.numpy().astype(np.float32)
        j_np = j_w.numpy().astype(np.float32)

    # Metrics: upper body, arm chain, wrists, scale-matched wrist-relative fingers, bone angles
    upper_ids = [i for i in (12, 13, 14, 15, 16, 17, 18, 19, 20, 21) if valid_all[i]]
    arm_ids = [i for i in (16, 17, 18, 19, 20, 21) if valid_all[i]]
    err_upper_mm = float(np.linalg.norm(j_np[:, upper_ids] - target_j55[:, upper_ids], axis=-1).mean() * 1000.0)
    err_arms_mm = float(np.linalg.norm(j_np[:, arm_ids] - target_j55[:, arm_ids], axis=-1).mean() * 1000.0)
    err_wrists_mm = float(np.linalg.norm(j_np[:, [20, 21]] - target_j55[:, [20, 21]], axis=-1).mean() * 1000.0)

    def _mean_bone_deg(edges: list[tuple[int, int]]) -> float:
        if not edges:
            return 0.0
        angs = []
        for a, b in edges:
            vp = j_np[:, b] - j_np[:, a]
            vt = target_j55[:, b] - target_j55[:, a]
            vp = vp / np.maximum(np.linalg.norm(vp, axis=-1, keepdims=True), 1e-6)
            vt = vt / np.maximum(np.linalg.norm(vt, axis=-1, keepdims=True), 1e-6)
            cos = np.clip((vp * vt).sum(axis=-1), -1.0, 1.0)
            angs.append(np.rad2deg(np.arccos(cos)))
        return float(np.mean(angs))

    # Scale-normalized wrist-relative finger MPJPE (isolates pure pose error from RAGE vs SMPL-X phalanx length diff)
    if l_fids:
        lp = j_np[:, l_fids] - j_np[:, 20:21]
        lt = target_j55[:, l_fids] - target_j55[:, 20:21]
        l_f_err_mm = float(np.linalg.norm(lp - lt, axis=-1).mean() * 1000.0)
        sl = float(np.linalg.norm(lp, axis=-1).mean() / max(np.linalg.norm(lt, axis=-1).mean(), 1e-4))
        l_f_scaled_mm = float(np.linalg.norm(lp - lt * sl, axis=-1).mean() * 1000.0)
    else:
        l_f_err_mm = l_f_scaled_mm = 0.0
    if r_fids:
        rp = j_np[:, r_fids] - j_np[:, 21:22]
        rt = target_j55[:, r_fids] - target_j55[:, 21:22]
        r_f_err_mm = float(np.linalg.norm(rp - rt, axis=-1).mean() * 1000.0)
        sr = float(np.linalg.norm(rp, axis=-1).mean() / max(np.linalg.norm(rt, axis=-1).mean(), 1e-4))
        r_f_scaled_mm = float(np.linalg.norm(rp - rt * sr, axis=-1).mean() * 1000.0)
    else:
        r_f_err_mm = r_f_scaled_mm = 0.0

    arm_edges = [(a, b) for (a, b) in ((16, 18), (18, 20), (17, 19), (19, 21)) if valid_all[a] and valid_all[b]]

    lhp_smplx = lhand_pose.detach().numpy().astype(np.float32)
    rhp_smplx = rhand_pose.detach().numpy().astype(np.float32)
    lhp_mano = lhp_smplx.copy()
    lhp_mano[:, :, 1] *= -1.0
    lhp_mano[:, :, 2] *= -1.0

    fit_out = dict(
        vertices_m=v_np,
        joints_55_m=j_np,
        betas=betas.detach().numpy().astype(np.float32),
        global_orient=global_orient.detach().numpy().astype(np.float32),
        transl_w=transl_w.detach().numpy().astype(np.float32),
        body_pose=body_pose.detach().numpy().reshape(T, 63).astype(np.float32),
        left_hand_pose_smplx=lhp_smplx.reshape(T, 45),
        right_hand_pose_smplx=rhp_smplx.reshape(T, 45),
        left_hand_pose_mano=lhp_mano.reshape(T, 45),
        right_hand_pose_mano=rhp_smplx.reshape(T, 45),
    )
    metrics = dict(
        upper_body_mpjpe_mm=round(err_upper_mm, 2),
        arm_chain_mpjpe_mm=round(err_arms_mm, 2),
        wrists_mpjpe_mm=round(err_wrists_mm, 2),
        left_finger_rel_mpjpe_mm=round(l_f_err_mm, 2),
        right_finger_rel_mpjpe_mm=round(r_f_err_mm, 2),
        left_finger_scale_norm_mpjpe_mm=round(l_f_scaled_mm, 2),
        right_finger_scale_norm_mpjpe_mm=round(r_f_scaled_mm, 2),
        body_bone_angle_err_deg=round(_mean_bone_deg(active_body_edges), 2),
        arm_bone_angle_err_deg=round(_mean_bone_deg(arm_edges), 2),
        left_finger_angle_err_deg=round(_mean_bone_deg(active_lf_edges), 2),
        right_finger_angle_err_deg=round(_mean_bone_deg(active_rf_edges), 2),
    )
    return fit_out, metrics


def export_handrender_npz_bundle(
    fit_out: dict[str, np.ndarray],
    out_dir: Path,
    seq_name: str,
    gender: str,
    fps: int = 30,
) -> dict[str, Any]:
    """Export exact `smplx_body_motion.py`-compatible smplx_body.npz, source_mano.npz, and motion.npz."""
    topo = load_topology()
    v_w = fit_out["vertices_m"]
    j_w = fit_out["joints_55_m"]
    T = len(v_w)
    v_l = v_w[:, topo["left_hand_idx"]]
    v_r = v_w[:, topo["right_hand_idx"]]

    min_sdfs, cent_dists = _hand_sdf_stats(v_l, v_r)
    j_l21 = _extract_j21(v_w, j_w, LEFT_J21_SPEC)
    j_r21 = _extract_j21(v_w, j_w, RIGHT_J21_SPEC)

    obj_rel, obj_part, obj_base_scale = SMALL_OBJECTS[0]
    obj_path = SAM3_ROOT / obj_rel
    obj_mesh = trimesh.load(obj_path, force="mesh", process=False, skip_materials=True)
    obj_min_z = float(obj_mesh.bounds[0][2])
    obj_center_xy = 0.5 * (obj_mesh.bounds[0][:2] + obj_mesh.bounds[1][:2])
    obj_scale = float(obj_base_scale * 0.80)
    obj_to_world = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 1, 4, 4)).copy()
    obj_to_world[:, 0, 0, 3] = 0.22 - obj_center_xy[0] * obj_scale
    obj_to_world[:, 0, 1, 3] = 0.20 - obj_center_xy[1] * obj_scale
    obj_to_world[:, 0, 2, 3] = 0.002 - obj_min_z * obj_scale

    frames = np.arange(T, dtype=np.int64)
    motion_arrays = dict(
        source_frame=frames,
        fps=np.int64(fps),
        hand_vertices_m=np.stack([v_l, v_r], axis=1).astype(np.float32),
        hand_valid=np.ones((T, 2), dtype=bool),
        frame_valid=np.ones(T, dtype=bool),
        hand_object_contact=np.zeros((T, 2), dtype=bool),
        object_to_world=obj_to_world.astype(np.float32),
        hand_ids=np.array(["left", "right"]),
        hand_sides=np.array(["left", "right"]),
        object_parts=np.array([obj_part]),
        object_mesh_path=np.array([obj_rel]),
        object_mesh_meters_per_unit=np.array([obj_scale], dtype=np.float64),
    )

    mano_arrays = dict(
        source_global_orient=np.zeros((T, 2, 3), dtype=np.float32),
        source_hand_pose=np.stack([fit_out["left_hand_pose_mano"], fit_out["right_hand_pose_mano"]], axis=1).astype(np.float32),
        source_transl_m=np.stack([j_l21[:, 0], j_r21[:, 0]], axis=1).astype(np.float32),
        source_betas=np.broadcast_to(fit_out["betas"][None, None, :], (T, 2, 10)).astype(np.float32).copy(),
        joints_source_m=np.stack([j_l21, j_r21], axis=1).astype(np.float32),
        source_pose_encoding=np.array("smplx_mano_axis_angle"),
        joint_definition=np.array("smplx_mano_21_reordered"),
        source_sequence_by_hand=np.array([seq_name, seq_name]),
        source_frame_by_hand=np.stack([frames, frames], axis=1),
        source_translation_offset_m=np.zeros((2, 3), dtype=np.float64),
        source_frames=frames,
        source_sequence=np.array(seq_name),
        hand_ids=np.array(["left", "right"]),
        hand_sides=np.array(["left", "right"]),
        hand_valid=np.ones((T, 2), dtype=bool),
        joint_names=SOURCE_JOINT_NAMES,
    )

    body_arrays = dict(
        vertices_m=v_w.astype(np.float32),
        gender=np.array(gender),
        head_center_m=j_w[:, 15].astype(np.float32),
        torso_center_m=j_w[:, 9].astype(np.float32),
        shoulder_m=j_w[:, [16, 17]].astype(np.float32),
        elbow_m=j_w[:, [18, 19]].astype(np.float32),
        betas=fit_out["betas"].astype(np.float32),
        joints_world_m=j_w.astype(np.float32),
        body_pose=fit_out["body_pose"].astype(np.float32),
        left_hand_pose=fit_out["left_hand_pose_smplx"].astype(np.float32),
        right_hand_pose=fit_out["right_hand_pose_smplx"].astype(np.float32),
        global_orient=fit_out["global_orient"].astype(np.float32),
    )

    p_body = out_dir / "smplx_body.npz"
    p_mano = out_dir / "source_mano.npz"
    p_mot = out_dir / "motion.npz"
    np.savez(p_body, **body_arrays)
    np.savez(p_mano, **mano_arrays)
    np.savez(p_mot, **motion_arrays)

    return dict(
        smplx_body_npz=str(p_body),
        source_mano_npz=str(p_mano),
        motion_npz=str(p_mot),
        min_hand_sdf_mm=round(float(min_sdfs.min() * 1000.0), 3),
        med_hand_cent_cm=round(float(np.median(cent_dists) * 100.0), 2),
    )


def generate_synthetic_gta6_sequence(dest_dir: Path, T: int = 16) -> Path:
    """Create a realistic 16-frame 58-joint GTA VI skeleton JSON folder for offline self-testing."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    model = load_smplx("male")
    R_ws = torch.as_tensor(R_W_FROM_S_NP, dtype=torch.float32)
    t_arr = np.linspace(0.0, 1.0, T, dtype=np.float32)
    wave = np.sin(np.pi * t_arr)

    bp = np.zeros((T, 21, 3), dtype=np.float32)
    bp[:, 0, 0] = -1.42; bp[:, 1, 0] = -1.42
    bp[:, 3, 0] = 1.45;  bp[:, 4, 0] = 1.45
    bp[:, 2, 0] = 0.06;  bp[:, 5, 0] = 0.06
    bp[:, 14, 1] = 0.14 * np.sin(2.0 * np.pi * t_arr)
    bp[:, 15, 0] = 0.30 + 0.55 * wave
    bp[:, 15, 1] = 0.35 + 0.30 * wave
    bp[:, 15, 2] = -0.82 + 0.32 * wave
    bp[:, 17, 1] = -1.05 - 0.55 * wave
    bp[:, 19, 0] = 0.18 * np.sin(2.0 * np.pi * t_arr)
    bp[:, 16, 0] = 0.25 + 0.22 * np.cos(np.pi * t_arr)
    bp[:, 16, 1] = -0.35 - 0.25 * wave
    bp[:, 16, 2] = 0.86 - 0.20 * wave
    bp[:, 18, 1] = 1.12 + 0.28 * wave
    bp[:, 20, 2] = -0.22 * wave

    lhp = np.zeros((T, 15, 3), dtype=np.float32)
    rhp = np.zeros((T, 15, 3), dtype=np.float32)
    for fi in range(12):
        lhp[:, fi, 2] = -(0.20 + 0.55 * wave)
        rhp[:, fi, 2] = +(0.15 + 0.65 * (1.0 - 0.5 * wave))
    rhp[:, 0:3, 2] *= 0.25
    lhp[:, 12:15, 1] = (0.35 + 0.25 * wave)[:, None]
    rhp[:, 12:15, 1] = (-0.35 - 0.20 * wave)[:, None]

    betas = np.array([0.45, -0.30, 0.20, 0.10, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    z3 = torch.zeros((T, 3), dtype=torch.float32)
    z10 = torch.zeros((T, 10), dtype=torch.float32)
    with torch.no_grad():
        out = model(
            betas=torch.as_tensor(betas)[None].expand(T, -1),
            global_orient=z3, transl=z3, jaw_pose=z3, leye_pose=z3, reye_pose=z3, expression=z10,
            body_pose=torch.as_tensor(bp.reshape(T, 63)),
            left_hand_pose=torch.as_tensor(lhp.reshape(T, 45)),
            right_hand_pose=torch.as_tensor(rhp.reshape(T, 45)),
        )
        j_w = (out.joints[:, :55] @ R_ws.T).numpy()

    R_gta = Rotation.from_euler("z", 127.0, degrees=True).as_matrix()
    t_gta = np.array([142.3, -891.5, 32.1], dtype=np.float64)
    j_gta = (j_w.astype(np.float64) @ R_gta.T) + t_gta[None, None, :]

    smplx_to_gta_name = {
        0: "SKEL_PELVIS", 1: "SKEL_L_THIGH", 2: "SKEL_R_THIGH",
        4: "SKEL_L_CALF", 5: "SKEL_R_CALF", 7: "SKEL_L_FOOT", 8: "SKEL_R_FOOT",
        12: "SKEL_NECK0", 13: "SKEL_L_CLAVICLE", 14: "SKEL_R_CLAVICLE", 15: "SKEL_HEAD",
        16: "SKEL_L_UPPERARM", 17: "SKEL_R_UPPERARM", 18: "SKEL_L_FOREARM", 19: "SKEL_R_FOREARM",
        20: "SKEL_L_HAND", 21: "SKEL_R_HAND",
    }
    for (side, d, p), s_idx in MCP_FIRST_FINGER_TO_SMPLX.items():
        smplx_to_gta_name[s_idx] = f"SKEL_{side.upper()}_FINGER{d}{p}"

    for fi in range(T):
        bones: dict[str, Any] = {
            bname: {"world": [round(float(x), 5) for x in j_gta[fi, s_idx]], "local_rot": [0.0, 0.0, 0.0]}
            for s_idx, bname in smplx_to_gta_name.items()
        }
        spine_ctrl = np.stack([j_gta[fi, 0], j_gta[fi, 3], j_gta[fi, 6], j_gta[fi, 9]], axis=0)
        bones["SKEL_SPINE_ROOT"] = {"world": [round(float(x), 5) for x in j_gta[fi, 0]], "local_rot": [0, 0, 0]}
        for si, sv in enumerate(np.linspace(0.0, 3.0, 6)):
            lo = int(np.floor(sv)); hi = min(3, lo + 1); frac = sv - lo
            pt = spine_ctrl[lo] * (1.0 - frac) + spine_ctrl[hi] * frac
            bones[f"SKEL_SPINE{si}"] = {"world": [round(float(x), 5) for x in pt], "local_rot": [0, 0, 0]}
        (dest_dir / f"dyn_f{fi+1:03d}.json").write_text(json.dumps({"frame_id": f"dyn_f{fi+1:03d}", "bones": bones}, indent=2))
    return dest_dir


def draw_skeleton_overlay(rgb_u8: np.ndarray, j55_w: np.ndarray, mask55: np.ndarray, cam: dict[str, Any]) -> np.ndarray:
    """Project GTA VI matched 3D joints onto the SAPIEN render for visual retargeting QA."""
    canvas = rgb_u8.copy()
    uv, z = project_points(j55_w, cam)
    H, W = canvas.shape[:2]

    def _draw_edges(edges, color, thickness):
        for a, b in edges:
            if not (mask55[a] and mask55[b]):
                continue
            if z[a] <= 0.05 or z[b] <= 0.05:
                continue
            pa = (int(round(uv[a, 0])), int(round(uv[a, 1])))
            pb = (int(round(uv[b, 0])), int(round(uv[b, 1])))
            cv2.line(canvas, pa, pb, color, thickness, lineType=cv2.LINE_AA)

    _draw_edges(BODY_BONE_EDGES, (0, 235, 255), 2)
    _draw_edges(LEFT_FINGER_EDGES, (60, 255, 100), 2)
    _draw_edges(RIGHT_FINGER_EDGES, (255, 95, 60), 2)

    for i in range(55):
        if not mask55[i] or z[i] <= 0.05:
            continue
        x, y = int(round(uv[i, 0])), int(round(uv[i, 1]))
        if 0 <= x < W and 0 <= y < H:
            col = (60, 255, 100) if 25 <= i < 40 else ((255, 95, 60) if i >= 40 else (255, 240, 80))
            rad = 3 if i < 25 else 2
            cv2.circle(canvas, (x, y), rad, col, -1, lineType=cv2.LINE_AA)
    return canvas


def render_verification_preview(
    fit_out: dict[str, np.ndarray],
    target_j55: np.ndarray,
    mask_j55: np.ndarray,
    gender: str,
    out_dir: Path,
    metrics: dict[str, Any],
    resolution: int = 448,
    spp: int = 24,
    hdri_override: Path | None = None,
    with_table: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Render 4 keyframes x (GTA6 Skeleton Overlay + 3 Calibrated Views + Exact L/R Hand Mask Overlay) & save masks."""
    verts_seq = fit_out["vertices_m"]
    j_seq = fit_out["joints_55_m"]
    T = len(verts_seq)
    sample_frames = sorted(set(np.linspace(0, T - 1, min(4, T), dtype=int).tolist()))

    renderer = StandaloneSapienRenderer(width=resolution, height=resolution, spp=spp, bounces=5, cache_dir=out_dir / ".cache")
    default_gta_hdri = Path("./data/leonida4d/hdris/leonida_beach_midday.hdr")
    if hdri_override and hdri_override.is_file():
        hdri_path = hdri_override
    elif default_gta_hdri.is_file():
        hdri_path = default_gta_hdri
    else:
        hdri_path = Path(renderer.assets["hdri"].get("leadenhall_market") or next(iter(renderer.assets["hdri"].values())))
    renderer.set_hdri(hdri_path, strength=1.0)

    rgb_dir = out_dir / "preview_rgb"
    mask_dir = out_dir / "preview_masks"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Frame cleanly around each keyframe's torso+hands center so high waving hands & dynamic combat lunges stay 100% in frame!
    linear_all: list[np.ndarray] = []
    masks_all: list[np.ndarray] = []
    cams_per_frame: list[list[dict[str, Any]]] = []
    gains_all: list[float] = []
    max_reproj = 0.0

    for fi in sample_frames:
        # Subject's local heading at frame fi so Front/Left/Right views track naturally even during combat turns!
        sh_xy = j_seq[fi, 17, :2] - j_seq[fi, 16, :2]
        yaw_deg = float(np.rad2deg(np.arctan2(sh_xy[1], sh_xy[0])))
        # Chest/shoulder midpoint slightly elevated to capture raised waving arms + upper torso + hips
        torso_c = j_seq[fi, 9]
        pelv_c = j_seq[fi, 0]
        head_c = j_seq[fi, 15]
        aim = (0.30 * pelv_c + 0.45 * torso_c + 0.25 * head_c).astype(np.float64)
        radius = 1.95
        cam_specs = [
            make_orbit_camera(aim, azimuth_deg=-12.0 - yaw_deg, elev_deg=14.0, radius_m=radius, hfov_deg=50.0, width=resolution, height=resolution, name="Front"),
            make_orbit_camera(aim, azimuth_deg=-78.0 - yaw_deg, elev_deg=16.0, radius_m=radius, hfov_deg=50.0, width=resolution, height=resolution, name="Left Side"),
            make_orbit_camera(aim, azimuth_deg=+46.0 - yaw_deg, elev_deg=24.0, radius_m=radius, hfov_deg=50.0, width=resolution, height=resolution, name="Front-Right"),
        ]
        cams_per_frame.append(cam_specs)

        renderer.populate_smplx_tabletop_scene(
            verts_world=verts_seq[fi],
            torso_center_z=float(torso_c[2]),
            gender=gender,
            cuff_m=0.14,
            with_table=with_table,
            with_object=False,
            table_z=float(verts_seq[fi, :, 2].min()) - 0.01,
        )
        for cam in cam_specs:
            hdr, sem, err = renderer.render_camera(cam)
            max_reproj = max(max_reproj, err)
            linear_all.append(hdr)
            masks_all.append(sem)
            fg = sem > 0
            luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
            med = float(np.percentile(luma[fg], 60)) if fg.any() else 0.25
            gains_all.append(float(np.clip(0.25 / max(med, 1e-4), 0.05, 64.0)))

    med_gain = float(np.median(gains_all))
    rgbs = tonemap_agx_batch(linear_all, [med_gain] * len(linear_all), look="AgX - Medium High Contrast")

    rows: list[Image.Image] = []
    mask_summary: list[dict[str, Any]] = []
    n_c = 3
    for r_idx, fi in enumerate(sample_frames):
        tiles: list[Image.Image] = []
        front_rgb = rgbs[r_idx * n_c]
        front_sem = masks_all[r_idx * n_c]
        cam_specs = cams_per_frame[r_idx]

        # Col 0: GTA VI 58-joint skeleton overlay on Front SAPIEN render
        ov_skel = draw_skeleton_overlay(front_rgb, target_j55[fi], mask_j55[fi], cam_specs[0])
        tiles.append(
            draw_label_bar(
                ov_skel,
                f"f{fi+1:03d}: GTA6 Skeleton Overlay",
                f"Arms={metrics['arm_chain_mpjpe_mm']:.1f}mm Wrists={metrics['wrists_mpjpe_mm']:.1f}mm Fing={metrics['left_finger_rel_mpjpe_mm']:.1f}/{metrics['right_finger_rel_mpjpe_mm']:.1f}mm",
            )
        )

        # Cols 1..3: Multi-view SAPIEN AgX RGB + save masks
        for c_idx, cam in enumerate(cam_specs):
            rgb = rgbs[r_idx * n_c + c_idx]
            sem = masks_all[r_idx * n_c + c_idx]
            Image.fromarray(rgb).save(rgb_dir / f"f{fi+1:03d}_cam{c_idx}.png")
            Image.fromarray(((sem == 1).astype(np.uint8) * 255)).save(mask_dir / f"f{fi+1:03d}_cam{c_idx}_left_hand.png")
            Image.fromarray(((sem == 2).astype(np.uint8) * 255)).save(mask_dir / f"f{fi+1:03d}_cam{c_idx}_right_hand.png")
            Image.fromarray(SEMANTIC_PALETTE[sem]).save(mask_dir / f"f{fi+1:03d}_cam{c_idx}_semantic.png")
            mask_summary.append(
                dict(
                    frame=fi + 1,
                    view=cam["name"],
                    left_hand_px=int((sem == 1).sum()),
                    right_hand_px=int((sem == 2).sum()),
                )
            )
            tiles.append(
                draw_label_bar(
                    rgb,
                    f"f{fi+1:03d}: {cam['name']}",
                    f"SMPL-X ({gender}) | {hdri_path.stem}",
                )
            )

        # Col 4: Exact L/R Hand Mask Overlay on Front view
        ov_mask = render_mask_overlay(front_rgb, front_sem, alpha=0.52)
        l_px = int((front_sem == 1).sum())
        r_px = int((front_sem == 2).sum())
        tiles.append(
            draw_label_bar(
                ov_mask,
                f"f{fi+1:03d}: Exact L/R Hand Masks",
                f"L(green)={l_px}px | R(red)={r_px}px | drift={max_reproj:.4f}px",
            )
        )

        row_im = Image.new("RGB", (sum(t.width for t in tiles) + 6 * (len(tiles) - 1), tiles[0].height), (10, 12, 16))
        x = 0
        for t in tiles:
            row_im.paste(t, (x, 0))
            x += t.width + 6
        rows.append(row_im)

    grid = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 8 * (len(rows) - 1)), (10, 12, 16))
    y = 0
    for r in rows:
        grid.paste(r, (0, y))
        y += r.height + 8
    preview_path = out_dir / "retarget_preview_grid.png"
    grid.save(preview_path)
    return preview_path, dict(hdri=str(hdri_path), max_reproj_px=round(max_reproj, 6), masks=mask_summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="GTA VI annotations dir, exported .npz, or JSON file")
    parser.add_argument("--actor-role", type=str, default="protagonist", help="Actor role in multi-actor annotations (e.g. protagonist, npc_2)")
    parser.add_argument("--actor-index", type=int, default=0, help="Fallback actor index if --actor-role not matched")
    parser.add_argument("--glob", type=str, default=None, help="Optional filename glob for directory input (defaults to dyn_f*.json if present)")
    parser.add_argument("--synthetic-demo", action="store_true", help="Generate synthetic 58-joint GTA VI sequence and run full self-test")
    parser.add_argument("--gender", choices=("neutral", "male", "female"), default="neutral")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--place-mode", choices=("canonical", "tabletop"), default="canonical")
    parser.add_argument("--steps-body", type=int, default=150)
    parser.add_argument("--steps-hands", type=int, default=150)
    parser.add_argument("--resolution", type=int, default=448)
    parser.add_argument("--spp", type=int, default=24)
    parser.add_argument("--hdri", type=Path, default=None, help="Optional HDRI path for verification preview")
    parser.add_argument("--with-table", action="store_true", help="Include tabletop slab in verification preview")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("./data/leonida4d/handrender_bridge_out/retarget_smplx"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_demo:
        skel_input = generate_synthetic_gta6_sequence(args.out_dir / "synthetic_gta6_skeleton", T=args.max_frames or 16)
        seq_name = "gta6_retarget/synthetic_demo"
    else:
        if not args.input:
            parser.error("Provide --input <dir_or_npz_or_json> or --synthetic-demo")
        skel_input = args.input
        seq_name = f"gta6_retarget/{skel_input.parent.name if skel_input.name == 'annotations' else skel_input.stem}"

    print(f"[Retarget] Loading GTA VI skeleton from {skel_input} (role={args.actor_role})...", flush=True)
    raw_j55, mask_j55, _, parse_meta = load_gta6_skeleton_sequence(
        skel_input,
        actor_role=args.actor_role,
        actor_index=args.actor_index,
        glob_pattern=args.glob,
        max_frames=args.max_frames,
    )
    print(
        f"  Frames={parse_meta['num_frames']} | Rig={parse_meta['finger_rig_mode']} (w->F10={parse_meta['median_wrist_to_finger10_cm']}cm) | "
        f"Matched SMPL-X={parse_meta['matched_smplx_joints']}/55 (fingers={parse_meta['matched_finger_joints']})",
        flush=True,
    )

    canon_j55, xform_info = canonicalize_to_handrender_world(raw_j55, mask_j55, place_mode=args.place_mode)

    t_fit = time.perf_counter()
    fit_out, metrics = retarget_to_smplx(
        canon_j55,
        mask_j55,
        gender=args.gender,
        steps_body=args.steps_body,
        steps_hands=args.steps_hands,
        rage_metacarpal_mode=(parse_meta["finger_rig_mode"] == "rage_metacarpal_base"),
    )
    fit_s = time.perf_counter() - t_fit
    print(f"  SMPL-X + MANO Fit ({fit_s:.2f}s): {metrics}", flush=True)

    export_info = export_handrender_npz_bundle(fit_out, args.out_dir, seq_name=seq_name, gender=args.gender, fps=args.fps)
    print(f"  Exported HandRender NPZs | min_hand_sdf={export_info['min_hand_sdf_mm']} mm", flush=True)

    preview_path = None
    render_info = None
    if not args.no_render:
        t_ren = time.perf_counter()
        preview_path, render_info = render_verification_preview(
            fit_out=fit_out,
            target_j55=canon_j55,
            mask_j55=mask_j55,
            gender=args.gender,
            out_dir=args.out_dir,
            metrics=metrics,
            resolution=args.resolution,
            spp=args.spp,
            hdri_override=args.hdri,
            with_table=args.with_table,
        )
        print(f"  SAPIEN Multi-View + L/R Mask Preview ({time.perf_counter()-t_ren:.2f}s): {preview_path}", flush=True)

    report = dict(
        input=str(skel_input),
        seq_name=seq_name,
        gender=args.gender,
        parse_meta=parse_meta,
        canonical_transform=xform_info,
        fit_metrics=metrics,
        fit_seconds=round(fit_s, 2),
        export=export_info,
        render_preview=render_info,
        preview_png=str(preview_path) if preview_path else None,
        total_seconds=round(time.perf_counter() - t0, 2),
    )
    report_path = args.out_dir / "retarget_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Retarget] DONE in {report['total_seconds']:.2f}s | Report: {report_path}")


if __name__ == "__main__":
    main()
