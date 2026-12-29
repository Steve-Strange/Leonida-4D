#!/usr/bin/env python3
r"""
Package Leonida-4D v3.0 (Track B — 100% Copyright-Free, Zero Game Pixels, Safe Everyday HOI Only)
into Multi-Config PyArrow Parquet + Native HF Dataset Viewer Images + MLCroissant 1.0 JSON-LD
+ Backwards-Compatible `smplx_clean` + Mandatory Pre-Upload Safety Audit.

Outputs to: E:\Games\GTA6-VIctory\OpenRelease\Leonida-4D\hf_release_staging_v3\
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent

# Strict Content-Safety Exclusion Policy (NON-NEGOTIABLE)
RESTRICTED_KEYWORDS = (
    "pistol",
    "weapon",
    "reload",
    "fire",
    "combat",
    "melee",
    "punch",
    "shoot",
    "bm07",
    "ep01_",
    "ep02_",
    "0x2df6dcc030ba4177",
)

# Forbidden internal path/IP/host leaks in public dataset metadata
INTERNAL_LEAK_PATTERNS = (
    r"192\.168\.\d+\.\d+",
    r"180\.76\.\d+\.\d+",
    r"101\.43\.\d+\.\d+",
    r"10\.126\.\d+\.\d+",
    r"10\.132\.\d+\.\d+",
    r"[A-Za-z]:\\Games\\",
    r"[A-Za-z]:\\GTA6-MV-Bench",
    r"[A-Za-z]:\\Users\\",
    r"/var/tmp/handrender",
    r"/mnt/cfs/",
    r"/home/wangziteng",
    r"hf_[A-Za-z0-9]{20,}",
)

DROP_LEGACY_KEYS = {
    "is_reloading",
    "is_shooting",
    "is_melee",
    "ammo_rounds",
    "handle",
    "files",
    "attached_entity",
    "mask_pixel_count",
    "mask_bbox_xyxy",
}

UNSEEN_LIGHTING_SEQS = {"bm04_cafe_trio_sunset", "bm05_vice_neon_night_trio"}


def is_restricted(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in RESTRICTED_KEYWORDS)


def round_nested(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [round_nested(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v, ndigits) for k, v in obj.items()}
    return obj


def compute_reproj_err_px(ann: Dict[str, Any]) -> float:
    """Compute median 3D-to-2D bone projection residual (px) from camera matrices."""
    cam = ann.get("camera", {})
    w2v = cam.get("world_to_view")
    v2c = cam.get("view_to_clip")
    res = ann.get("resolution") or [1920, 1080]
    if not w2v or not v2c or len(w2v) != 16 or len(v2c) != 16:
        return -1.0
    W, H = float(res[0]), float(res[1])
    V = np.asarray(w2v, dtype=np.float64).reshape(4, 4)
    P = np.asarray(v2c, dtype=np.float64).reshape(4, 4)
    VP = V @ P
    errs = []
    for act in ann.get("actors", []):
        bones = act.get("bones", {})
        if not isinstance(bones, dict):
            continue
        for b in bones.values():
            if not b.get("visible", True) and not b.get("on_screen", True):
                continue
            w = b.get("world")
            s = b.get("screen")
            if w and s and len(w) == 3 and len(s) >= 2:
                if 0.0 <= s[0] <= 1.0 and 0.0 <= s[1] <= 1.0:
                    c = np.array([w[0], w[1], w[2], 1.0], dtype=np.float64) @ VP
                    if abs(c[3]) > 1e-6:
                        u = (c[0] / c[3] * 0.5 + 0.5) * W
                        v = (0.5 - c[1] / c[3] * 0.5) * H
                        errs.append(math.hypot(u - s[0] * W, v - s[1] * H))
    if not errs:
        return -1.0
    return round(float(np.median(errs)), 4)


def sanitize_camera_k(ann: Dict[str, Any]) -> str:
    cam = ann.get("camera", {})
    payload = {
        "resolution": ann.get("resolution", [1920, 1080]),
        "intrinsics_K": round_nested(cam.get("intrinsics_K"), 4),
        "fov_deg": round(float(cam.get("fov_deg", 0.0)), 4),
        "near_clip": round(float(cam.get("near_clip", 0.0)), 5),
        "far_clip": round(float(cam.get("far_clip", 0.0)), 2),
    }
    return json.dumps(payload, separators=(",", ":"))


def sanitize_camera_rt(ann: Dict[str, Any]) -> str:
    cam = ann.get("camera", {})
    payload = {
        "pos": round_nested(cam.get("pos"), 4),
        "rot_rad": round_nested(cam.get("rot_rad"), 5),
        "world_to_view": round_nested(cam.get("world_to_view"), 6),
        "view_to_clip": round_nested(cam.get("view_to_clip"), 6),
        "orbit": round_nested(cam.get("orbit"), 4),
    }
    return json.dumps(payload, separators=(",", ":"))


def sanitize_skeletons_58joint(ann: Dict[str, Any]) -> Tuple[str, int]:
    clean_actors = []
    for act in ann.get("actors", []):
        mname = str(act.get("model_name", ""))
        if is_restricted(mname):
            continue
        bones_in = act.get("bones", {})
        clean_bones = {}
        if isinstance(bones_in, dict):
            for bname, b in bones_in.items():
                if not isinstance(b, dict):
                    continue
                clean_bones[bname] = {
                    "w": round_nested(b.get("world"), 4),
                    "lp": round_nested(b.get("local_pos"), 4),
                    "lr": round_nested(b.get("local_rot"), 4),
                    "vis": bool(b.get("visible", b.get("on_screen", False))),
                }
        clean_actors.append(
            {
                "id": int(act.get("instance_id", 0)),
                "role": str(act.get("role", "actor")),
                "pos": round_nested(act.get("world_pos"), 4),
                "heading_rad": round(float(act.get("heading_rad", 0.0)), 4),
                "speed_mps": round(float(act.get("speed_mps", 0.0)), 4),
                "bone_count": len(clean_bones),
                "bones": clean_bones,
            }
        )
    return json.dumps(clean_actors, separators=(",", ":")), len(clean_actors)


def sanitize_objects_6dof(ann: Dict[str, Any]) -> Tuple[str, int, float, str]:
    clean_objs = []
    min_dist_m = 999.0
    closest_finger = ""
    for o in ann.get("objects", []):
        mname = str(o.get("model_name", ""))
        mkey = str(o.get("model_key", ""))
        if is_restricted(mname + " " + mkey):
            continue
        d_l = o.get("dist_to_L_hand_m")
        d_r = o.get("dist_to_R_hand_m")
        for d_val, f_key in ((d_l, "closest_finger_L"), (d_r, "closest_finger_R")):
            if isinstance(d_val, (int, float)) and 0.0 <= float(d_val) < min_dist_m:
                min_dist_m = float(d_val)
                closest_finger = str(o.get(f_key, ""))
        item = {
            "object_id": o.get("object_id"),
            "model_name": mname,
            "model_key": mkey,
            "owner_actor_id": o.get("owner_actor_id"),
            "world_pos": round_nested(o.get("world_pos", o.get("pos")), 4),
            "rot_rad": round_nested(o.get("rot_rad"), 5),
            "obb_min_local": round_nested(o.get("obb_min_local"), 4),
            "obb_max_local": round_nested(o.get("obb_max_local"), 4),
            "right_vec": round_nested(o.get("right_vec"), 4),
            "forward_vec": round_nested(o.get("forward_vec"), 4),
            "up_vec": round_nested(o.get("up_vec"), 4),
            "obb_source": o.get("obb_source", "vi_entity_bbox"),
            "dist_to_L_hand_m": round(float(d_l), 4) if isinstance(d_l, (int, float)) else None,
            "dist_to_R_hand_m": round(float(d_r), 4) if isinstance(d_r, (int, float)) else None,
            "closest_finger_L": o.get("closest_finger_L"),
            "closest_finger_R": o.get("closest_finger_R"),
            "hand_contact_L": bool(o.get("hand_contact_L", False)),
            "hand_contact_R": bool(o.get("hand_contact_R", False)),
        }
        clean_objs.append(item)
    min_mm = round(min_dist_m * 1000.0, 2) if min_dist_m < 900.0 else -1.0
    return json.dumps(clean_objs, separators=(",", ":")), len(clean_objs), min_mm, closest_finger


def infer_pipeline_name(episode_id: str) -> str:
    # e.g. v4lh002_lh02_cafe_service_and_dining_flow_midday_harsh -> lh02_cafe_service_and_dining_flow
    m = re.match(
        r"^v4lh\d+_(lh\d+_.+?)_(sunrise_warm|midday_harsh|afternoon_clear|overcast_diffuse|golden_backlight|neon_night|rain_wet_reflect)$",
        episode_id,
    )
    if m:
        return m.group(1)
    return episode_id


def infer_stage_from_frame(frame_id: str, seg_lookup: Dict[str, Tuple[int, str]], action: str) -> Tuple[int, str]:
    if frame_id in seg_lookup:
        return seg_lookup[frame_id]
    m = re.match(r"^0([1-4])_", frame_id)
    if m:
        return int(m.group(1)), action
    if frame_id.startswith("kf2_"):
        return 5, f"milestone_02:{action}"
    if frame_id.startswith("kf4_"):
        return 6, f"milestone_04:{action}"
    return 0, action


def build_hf_metadata(schema: pa.Schema, image_cols: set[str] | None = None) -> bytes:
    """Create official HuggingFace `datasets` Arrow schema metadata so Dataset Viewer renders Image() natively."""
    image_cols = image_cols or set()
    features: Dict[str, Any] = {}
    for field in schema:
        name = field.name
        if name in image_cols:
            features[name] = {"_type": "Image"}
            continue
        t = field.type
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            features[name] = {"dtype": "string", "_type": "Value"}
        elif pa.types.is_int32(t):
            features[name] = {"dtype": "int32", "_type": "Value"}
        elif pa.types.is_int64(t):
            features[name] = {"dtype": "int64", "_type": "Value"}
        elif pa.types.is_float32(t):
            features[name] = {"dtype": "float32", "_type": "Value"}
        elif pa.types.is_float64(t):
            features[name] = {"dtype": "float64", "_type": "Value"}
        elif pa.types.is_boolean(t):
            features[name] = {"dtype": "bool", "_type": "Value"}
        else:
            features[name] = {"dtype": "string", "_type": "Value"}
    return json.dumps({"info": {"features": features}}).encode("utf-8")


def write_parquet_with_hf_meta(
    rows: List[Dict[str, Any]],
    schema: pa.Schema,
    out_path: Path,
    image_cols: set[str] | None = None,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hf_meta = build_hf_metadata(schema, image_cols=image_cols)
    schema_with_meta = schema.with_metadata({b"huggingface": hf_meta})
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    table = pa.Table.from_pydict(cols, schema=schema_with_meta)
    pq.write_table(table, out_path, compression="zstd", compression_level=6, use_dictionary=True)
    return table.num_rows


def load_compact_png_bytes(img_path: Path, max_side: int = 512) -> Dict[str, Any]:
    """Load an open-source SAPIEN PNG as a crisp compact PNG struct {bytes, path} for HF Image()."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return {"bytes": buf.getvalue(), "path": img_path.name}


# =============================================================================
# Config 1: long_horizon_4d_kinematics
# =============================================================================
def build_config_long_horizon(episodes_root: Path, out_parquet: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    ep_passed = 0
    ep_skipped = 0
    v4lh_dirs = sorted(p for p in episodes_root.glob("v4lh*") if p.is_dir())
    for ep in v4lh_dirs:
        if is_restricted(ep.name):
            ep_skipped += 1
            continue
        qa_path = ep / "clipping_qa.json"
        if not qa_path.exists():
            ep_skipped += 1
            continue
        qa = json.loads(qa_path.read_text(encoding="utf-8"))
        if qa.get("qa_pass") is not True:
            ep_skipped += 1
            continue

        ep_passed += 1
        wall_clip = float(qa.get("wall_clip_ratio", 0.0))
        min_inter = float(qa.get("min_inter_actor_torso_dist_m", qa.get("min_inter_actor_bone_dist_m", 0.0)))
        pipeline_name = infer_pipeline_name(ep.name)

        # Build frame_id -> (stage_idx, stage_label) lookup from episode_segments.json
        seg_lookup: Dict[str, Tuple[int, str]] = {}
        seg_path = ep / "episode_segments.json"
        if seg_path.exists():
            seg_data = json.loads(seg_path.read_text(encoding="utf-8"))
            segs = seg_data.get("segments", [])
            timeline = seg_data.get("frame_timeline", [])
            for tf in timeline:
                fidx = int(tf.get("frame_idx", -1))
                fid = str(tf.get("frame_id", ""))
                s_idx = 0
                s_lbl = str(tf.get("phase") or tf.get("intent") or "")
                for s in segs:
                    if int(s.get("start_frame", -1)) <= fidx <= int(s.get("end_frame", -1)):
                        s_idx = int(s.get("segment_id", 0))
                        s_lbl = str(s.get("phase") or s.get("intent") or s_lbl)
                        break
                if fid:
                    seg_lookup[fid] = (s_idx, s_lbl)

        ann_files = sorted((ep / "annotations").glob("*.json"))
        for idx, ap in enumerate(ann_files):
            a = json.loads(ap.read_text(encoding="utf-8"))
            action = str(a.get("action", ""))
            if is_restricted(action):
                continue
            frame_id = str(a.get("frame_id", ap.stem))
            cam = a.get("camera", {})
            view_type = str(cam.get("cam_type", "exo")).lower()
            cam_tag = str(cam.get("cam_tag", frame_id))
            stage_idx, stage_label = infer_stage_from_frame(frame_id, seg_lookup, action)
            if is_restricted(stage_label):
                continue
            skel_json, num_actors = sanitize_skeletons_58joint(a)
            obj_json, num_props, _, _ = sanitize_objects_6dof(a)
            reproj = compute_reproj_err_px(a)

            rows.append(
                {
                    "episode_id": ep.name,
                    "frame_idx": idx,
                    "frame_id": frame_id,
                    "view_type": view_type,
                    "cam_tag": cam_tag,
                    "pipeline_name": pipeline_name,
                    "scene_tag": str(a.get("scene_tag", "")),
                    "lighting": str(a.get("lighting_tag", "")),
                    "stage_idx": stage_idx,
                    "stage_label": stage_label,
                    "num_actors": num_actors,
                    "num_props": num_props,
                    "reproj_err_px": reproj,
                    "wall_clip_ratio": wall_clip,
                    "min_inter_actor_dist_m": min_inter,
                    "camera_K_json": sanitize_camera_k(a),
                    "camera_RT_json": sanitize_camera_rt(a),
                    "skeletons_58joint_3d_json": skel_json,
                    "objects_6dof_obb_json": obj_json,
                    "safety_tier": "safe_everyday_hoi",
                }
            )

    schema = pa.schema(
        [
            ("episode_id", pa.string()),
            ("frame_idx", pa.int32()),
            ("frame_id", pa.string()),
            ("view_type", pa.string()),
            ("cam_tag", pa.string()),
            ("pipeline_name", pa.string()),
            ("scene_tag", pa.string()),
            ("lighting", pa.string()),
            ("stage_idx", pa.int32()),
            ("stage_label", pa.string()),
            ("num_actors", pa.int32()),
            ("num_props", pa.int32()),
            ("reproj_err_px", pa.float32()),
            ("wall_clip_ratio", pa.float32()),
            ("min_inter_actor_dist_m", pa.float32()),
            ("camera_K_json", pa.string()),
            ("camera_RT_json", pa.string()),
            ("skeletons_58joint_3d_json", pa.string()),
            ("objects_6dof_obb_json", pa.string()),
            ("safety_tier", pa.string()),
        ]
    )
    n = write_parquet_with_hf_meta(rows, schema, out_parquet)
    mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"[Config 1: long_horizon_4d_kinematics] {n} rows ({ep_passed} QA-passed episodes, {ep_skipped} skipped) -> {mb:.2f} MB")
    return {"rows": n, "episodes_passed": ep_passed, "episodes_skipped": ep_skipped, "size_mb": round(mb, 2)}


# =============================================================================
# Config 2: multiview_dome_geometry
# =============================================================================
def build_config_multiview_dome(mv_dataset_root: Path, rc_dataset_root: Path, out_parquet: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    sources: List[Tuple[str, Path]] = []

    for d in sorted(mv_dataset_root.glob("v4mv*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v4_native_10cam_dome", d))
    for d in sorted(mv_dataset_root.glob("v3_*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v3_workshop_dome", d))
    for d in sorted(rc_dataset_root.glob("bm*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v1_core_benchmark_dome", d))

    seq_count = 0
    for tier, d in sources:
        ann_dir = d / "annotations"
        if not ann_dir.exists():
            continue
        ann_files = sorted(ann_dir.glob("*.json"))
        if not ann_files:
            continue
        seq_count += 1
        rig_type = "cube15" if "cube15" in d.name else ("e01_04" if "e01_04" in d.name else "multi_cam_dome")
        split_name = "test_cross_lighting" if d.name in UNSEEN_LIGHTING_SEQS else "train"
        for idx, ap in enumerate(ann_files):
            a = json.loads(ap.read_text(encoding="utf-8"))
            action = str(a.get("action", ""))
            if is_restricted(action):
                continue
            cam = a.get("camera", {})
            skel_json, num_actors = sanitize_skeletons_58joint(a)
            obj_json, num_props, _, _ = sanitize_objects_6dof(a)
            reproj = compute_reproj_err_px(a)
            rows.append(
                {
                    "sequence_id": d.name,
                    "source_tier": tier,
                    "split": split_name,
                    "frame_idx": idx,
                    "frame_id": str(a.get("frame_id", ap.stem)),
                    "rig_type": rig_type,
                    "view_type": str(cam.get("cam_type", "exo")).lower(),
                    "cam_tag": str(cam.get("cam_tag", ap.stem)),
                    "scene_tag": str(a.get("scene_tag", "")),
                    "lighting": str(a.get("lighting_tag", "")),
                    "action": action,
                    "num_actors": num_actors,
                    "num_props": num_props,
                    "reproj_err_px": reproj,
                    "camera_K_json": sanitize_camera_k(a),
                    "camera_RT_json": sanitize_camera_rt(a),
                    "skeletons_58joint_3d_json": skel_json,
                    "objects_6dof_obb_json": obj_json,
                    "safety_tier": "safe_everyday_hoi",
                }
            )

    schema = pa.schema(
        [
            ("sequence_id", pa.string()),
            ("source_tier", pa.string()),
            ("split", pa.string()),
            ("frame_idx", pa.int32()),
            ("frame_id", pa.string()),
            ("rig_type", pa.string()),
            ("view_type", pa.string()),
            ("cam_tag", pa.string()),
            ("scene_tag", pa.string()),
            ("lighting", pa.string()),
            ("action", pa.string()),
            ("num_actors", pa.int32()),
            ("num_props", pa.int32()),
            ("reproj_err_px", pa.float32()),
            ("camera_K_json", pa.string()),
            ("camera_RT_json", pa.string()),
            ("skeletons_58joint_3d_json", pa.string()),
            ("objects_6dof_obb_json", pa.string()),
            ("safety_tier", pa.string()),
        ]
    )
    n = write_parquet_with_hf_meta(rows, schema, out_parquet)
    mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"[Config 2: multiview_dome_geometry] {n} rows ({seq_count} dome sequences) -> {mb:.2f} MB")
    return {"rows": n, "sequences": seq_count, "size_mb": round(mb, 2)}


# =============================================================================
# Config 3: macro_hand_object_3d
# =============================================================================
def build_config_macro_hand_object(macro_root: Path, out_parquet: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    sources: List[Tuple[str, Path]] = []

    for d in sorted(macro_root.glob("v4mac*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v4_native_macro_16view", d))
    for d in sorted(macro_root.glob("v3mac*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v3_macro_16view", d))
    for d in sorted(macro_root.glob("mac_*")):
        if d.is_dir() and not is_restricted(d.name):
            sources.append(("v2_macro_16view", d))

    scan_count = 0
    for tier, d in sources:
        ann_dir = d / "annotations"
        if not ann_dir.exists():
            continue
        ann_files = sorted(ann_dir.glob("*.json"))
        if not ann_files:
            continue
        # Peek first frame to ensure no restricted objects/actions
        first_ann = json.loads(ann_files[0].read_text(encoding="utf-8"))
        peek_txt = str(first_ann.get("action", "")) + " " + " ".join(
            str(o.get("model_name", "")) + " " + str(o.get("model_key", "")) for o in first_ann.get("objects", [])
        )
        if is_restricted(peek_txt):
            continue

        scan_count += 1
        for idx, ap in enumerate(ann_files):
            a = json.loads(ap.read_text(encoding="utf-8"))
            action = str(a.get("action", ""))
            if is_restricted(action):
                continue
            frame_id = str(a.get("frame_id", ap.stem))
            cam = a.get("camera", {})
            orbit = cam.get("orbit") or {}
            dist_m = float(orbit.get("dist_m", 0.56) or 0.56)
            az_deg = float(orbit.get("azim_deg", 0.0) or 0.0)
            el_deg = float(orbit.get("elev_deg", 0.0) or 0.0)
            m_ring = re.search(r"_r(\d+)_", frame_id)
            ring_idx = int(m_ring.group(1)) if m_ring else (0 if idx < 8 else 1)
            # Compute spatial resolution (mm/px) at orbit distance from focal length fx
            K = cam.get("intrinsics_K") or [[1568.0, 0, 960], [0, 1568.0, 540], [0, 0, 1]]
            fx = float(K[0][0]) if K and K[0] and K[0][0] else 1568.0
            mm_per_px = round((dist_m * 1000.0) / fx, 4) if dist_m > 0 else 0.0

            skel_json, num_actors = sanitize_skeletons_58joint(a)
            obj_json, num_props, min_dist_mm, closest_finger = sanitize_objects_6dof(a)
            reproj = compute_reproj_err_px(a)
            rows.append(
                {
                    "scan_id": d.name,
                    "source_tier": tier,
                    "frame_idx": idx,
                    "frame_id": frame_id,
                    "ring_idx": ring_idx,
                    "azimuth_deg": az_deg,
                    "elevation_deg": el_deg,
                    "orbit_dist_m": round(dist_m, 4),
                    "mm_per_px": mm_per_px,
                    "scene_tag": str(a.get("scene_tag", "")),
                    "lighting": str(a.get("lighting_tag", "")),
                    "action": action,
                    "num_actors": num_actors,
                    "num_props": num_props,
                    "min_hand_obj_dist_mm": min_dist_mm,
                    "closest_finger": closest_finger,
                    "reproj_err_px": reproj,
                    "camera_K_json": sanitize_camera_k(a),
                    "camera_RT_json": sanitize_camera_rt(a),
                    "skeletons_58joint_3d_json": skel_json,
                    "objects_6dof_obb_json": obj_json,
                    "safety_tier": "safe_everyday_hoi",
                }
            )

    schema = pa.schema(
        [
            ("scan_id", pa.string()),
            ("source_tier", pa.string()),
            ("frame_idx", pa.int32()),
            ("frame_id", pa.string()),
            ("ring_idx", pa.int32()),
            ("azimuth_deg", pa.float32()),
            ("elevation_deg", pa.float32()),
            ("orbit_dist_m", pa.float32()),
            ("mm_per_px", pa.float32()),
            ("scene_tag", pa.string()),
            ("lighting", pa.string()),
            ("action", pa.string()),
            ("num_actors", pa.int32()),
            ("num_props", pa.int32()),
            ("min_hand_obj_dist_mm", pa.float32()),
            ("closest_finger", pa.string()),
            ("reproj_err_px", pa.float32()),
            ("camera_K_json", pa.string()),
            ("camera_RT_json", pa.string()),
            ("skeletons_58joint_3d_json", pa.string()),
            ("objects_6dof_obb_json", pa.string()),
            ("safety_tier", pa.string()),
        ]
    )
    n = write_parquet_with_hf_meta(rows, schema, out_parquet)
    mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"[Config 3: macro_hand_object_3d] {n} rows ({scan_count} macro scans) -> {mb:.2f} MB")
    return {"rows": n, "scans": scan_count, "size_mb": round(mb, 2)}


# =============================================================================
# Config 4: sapien_physx_grasp_benchmark (with native HF inline Image() columns!)
# =============================================================================
def build_config_sapien_physx(
    bridge_qa: Path,
    assets_dir: Path,
    out_parquet: Path,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    renders_dir = assets_dir / "sapien_renders"

    # Pre-cache compact PNG image dicts so repeated references are fast and identical (compresses super well!)
    img_cache: Dict[Path, Dict[str, Any]] = {}

    def get_img(p: Path) -> Dict[str, Any]:
        if p not in img_cache:
            img_cache[p] = load_compact_png_bytes(p, max_side=480)
        return img_cache[p]

    # Part 1: 216 individual PhysX 240Hz rollouts from sapien_v4_stability_report.json
    rep_v4 = json.loads((bridge_qa / "sapien_v4_stability_report.json").read_text(encoding="utf-8"))
    v4_count = 0
    for obj_id in rep_v4["objects_order"]:
        po = rep_v4["per_object"][obj_id]
        disp_name = str(po.get("display_en", obj_id))
        cad_rel = f"assets/cad_meshes/cad_{obj_id}_watertight.obj"
        obj_render_dir = renders_dir / obj_id

        for cond in rep_v4["conditions"]:
            sqa = po["static_qa"][cond]
            by_st = po["physx_rollouts"][cond]["by_stress_test"]
            # Pick crisp 100% open-source SAPIEN Vulkan RT + AgX preview & SDF heatmap
            if cond == "static_pen_fail":
                prev_img = get_img(obj_render_dir / "fail_f036.png")
                hmap_img = get_img(obj_render_dir / "sdf_heatmap_fail.png")
            elif cond == "native_raw":
                prev_img = get_img(obj_render_dir / "pass_f000.png")
                hmap_img = get_img(obj_render_dir / "sdf_heatmap_fail.png")
            else:
                prev_img = get_img(obj_render_dir / "pass_f036.png")
                hmap_img = get_img(obj_render_dir / "sdf_heatmap_pass.png")

            for st in rep_v4["stress_tests"]:
                sdata = by_st[st]
                for r in sdata["regimes"]:
                    mass_kg = float(r["mass_kg"])
                    mu = float(r["mu"])
                    dropped = bool(r["dropped"])
                    rollout_id = f"v4_{obj_id}__{cond}__{st}__m{mass_kg:.2f}_mu{mu:.1f}"
                    rows.append(
                        {
                            "benchmark_suite": "v4_grasp_stability_216",
                            "rollout_id": rollout_id,
                            "object_id": obj_id,
                            "object_display_name": disp_name,
                            "condition": cond,
                            "stress_test": st,
                            "eval_split": "native_v4",
                            "mass_kg": mass_kg,
                            "friction_mu": mu,
                            "num_rollouts_aggregated": 1,
                            "max_pen_mm": float(sqa.get("max_pen_mm", 0.0)),
                            "pen_vol_cm3": float(sqa.get("pen_vol_cm3", 0.0)),
                            "fingertip_gap_mm": float(sqa.get("fingertip_gap_mm", 0.0)),
                            "active_contact_fingers": float(sqa.get("active_contact_fingers", 0.0)),
                            "ferrari_canny_eps": float(sqa.get("ferrari_canny_eps", 0.0)),
                            "final_com_drift_mm": float(r.get("final_disp_mm", 0.0)),
                            "final_rot_drift_deg": float(r.get("final_rot_deg", 0.0)),
                            "dropped": dropped,
                            "drop_rate_pct": 100.0 if dropped else 0.0,
                            "pass_rate_pct": 0.0 if dropped else 100.0,
                            "cad_mesh_path": cad_rel,
                            "curve_t_s_json": json.dumps(round_nested(r.get("curve_t_s", []), 3), separators=(",", ":")),
                            "curve_disp_mm_json": json.dumps(round_nested(r.get("curve_disp_mm", []), 2), separators=(",", ":")),
                            "preview_image": prev_img,
                            "sdf_heatmap_image": hmap_img,
                            "safety_tier": "safe_everyday_hoi",
                        }
                    )
                    v4_count += 1

    # Part 2: 40 counterfactual gravity regime summaries covering 440 PhysX 240Hz rollouts
    e5 = json.loads((bridge_qa / "exp5_and_counterfactual_metrics.json").read_text(encoding="utf-8"))
    pa_data = e5["part_a_counterfactual_and_free_dynamics_gravity"]
    cf_count = 0
    cf_rollout_sum = 0
    for obj_id in pa_data["objects_order"]:
        po = pa_data["per_object"][obj_id]
        disp_name = str(po.get("display_name", obj_id))
        split_name = str(po.get("split", "train"))
        cad_rel = f"assets/cad_meshes/cad_{obj_id}_watertight.obj"
        cf_dir = renders_dir / "counterfactual" / obj_id
        fdg = po["free_dynamics_gravity"]
        eval_frames = fdg.get("eval_frames", [])
        n_frames = len(eval_frames) if eval_frames else 11
        curve_t = fdg.get("overall", {}).get("curve_t_s", [])

        for rkey, rdata in fdg["regimes"].items():
            mass_kg = float(rdata["mass_kg"])
            mu = float(rdata["mu"])
            fc_key = f"mu_{mu:.1f}"
            for phase_src, cond_lbl in (("before", "raw_ik_before"), ("after", "stage_c_after")):
                sqa = po["static_qa"][phase_src]
                pdat = rdata[phase_src]
                fc_eps = float(po["ferrari_canny"].get(fc_key, {}).get(phase_src, 0.0))
                drop_pct = float(pdat.get("drop_rate_pct", 0.0))
                if phase_src == "before":
                    prev_p = cf_dir / "midday_before_hmap_rear.png"
                    hmap_p = cf_dir / "midday_before_hmap_rear.png"
                else:
                    prev_p = cf_dir / "midday_after_front.png"
                    hmap_p = cf_dir / "midday_after_hmap_rear.png"
                prev_img = get_img(prev_p)
                hmap_img = get_img(hmap_p)
                rows.append(
                    {
                        "benchmark_suite": "counterfactual_gravity_440",
                        "rollout_id": f"cf_{obj_id}__{cond_lbl}__{rkey}",
                        "object_id": obj_id,
                        "object_display_name": disp_name,
                        "condition": cond_lbl,
                        "stress_test": "free_dynamics_gravity",
                        "eval_split": split_name,
                        "mass_kg": mass_kg,
                        "friction_mu": mu,
                        "num_rollouts_aggregated": n_frames,
                        "max_pen_mm": float(sqa.get("max_pen_mm", 0.0)),
                        "pen_vol_cm3": float(sqa.get("pen_vol_cm3", 0.0)),
                        "fingertip_gap_mm": float(sqa.get("tip_gap_mm", 0.0)),
                        "active_contact_fingers": 5.0 if float(sqa.get("stable_contact_lt5mm_pct", 0.0)) >= 99.0 else 0.0,
                        "ferrari_canny_eps": fc_eps,
                        "final_com_drift_mm": float(pdat.get("disp_10_mm_median", pdat.get("disp_10_mm_mean", 0.0))),
                        "final_rot_drift_deg": float(pdat.get("rot_10_deg_mean", 0.0)),
                        "dropped": drop_pct >= 50.0,
                        "drop_rate_pct": drop_pct,
                        "pass_rate_pct": round(100.0 - drop_pct, 2),
                        "cad_mesh_path": cad_rel,
                        "curve_t_s_json": json.dumps(round_nested(curve_t, 3), separators=(",", ":")),
                        "curve_disp_mm_json": json.dumps(
                            round_nested(pdat.get("median_curve_disp_mm", pdat.get("mean_curve_disp_mm", [])), 2),
                            separators=(",", ":"),
                        ),
                        "preview_image": prev_img,
                        "sdf_heatmap_image": hmap_img,
                        "safety_tier": "safe_everyday_hoi",
                    }
                )
                cf_count += 1
                cf_rollout_sum += n_frames

    img_struct = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    schema = pa.schema(
        [
            ("benchmark_suite", pa.string()),
            ("rollout_id", pa.string()),
            ("object_id", pa.string()),
            ("object_display_name", pa.string()),
            ("condition", pa.string()),
            ("stress_test", pa.string()),
            ("eval_split", pa.string()),
            ("mass_kg", pa.float32()),
            ("friction_mu", pa.float32()),
            ("num_rollouts_aggregated", pa.int32()),
            ("max_pen_mm", pa.float32()),
            ("pen_vol_cm3", pa.float32()),
            ("fingertip_gap_mm", pa.float32()),
            ("active_contact_fingers", pa.float32()),
            ("ferrari_canny_eps", pa.float32()),
            ("final_com_drift_mm", pa.float32()),
            ("final_rot_drift_deg", pa.float32()),
            ("dropped", pa.bool_()),
            ("drop_rate_pct", pa.float32()),
            ("pass_rate_pct", pa.float32()),
            ("cad_mesh_path", pa.string()),
            ("curve_t_s_json", pa.string()),
            ("curve_disp_mm_json", pa.string()),
            ("preview_image", img_struct),
            ("sdf_heatmap_image", img_struct),
            ("safety_tier", pa.string()),
        ]
    )
    n = write_parquet_with_hf_meta(rows, schema, out_parquet, image_cols={"preview_image", "sdf_heatmap_image"})
    mb = out_parquet.stat().st_size / (1024 * 1024)
    print(
        f"[Config 4: sapien_physx_grasp_benchmark] {n} rows "
        f"({v4_count} individual v4 + {cf_count} counterfactual summaries = {v4_count + cf_rollout_sum} PhysX rollouts) -> {mb:.2f} MB"
    )
    return {
        "rows": n,
        "v4_rollouts": v4_count,
        "cf_summary_rows": cf_count,
        "total_physx_rollouts": v4_count + cf_rollout_sum,
        "size_mb": round(mb, 2),
    }


# =============================================================================
# Config 5: benchmarks_eval_splits
# =============================================================================
def build_config_benchmarks(bridge_qa: Path, out_parquet: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    def add(bid: str, exp: str, sec: str, method: str, split: str, n: int, mname: str, mval: float, extra: Dict[str, Any], notes: str):
        rows.append(
            {
                "benchmark_id": bid,
                "experiment_name": exp,
                "table_section": sec,
                "method_or_slice": method,
                "eval_split": split,
                "num_samples": int(n),
                "primary_metric_name": mname,
                "primary_metric_value": float(mval),
                "secondary_metrics_json": json.dumps(extra, separators=(",", ":")),
                "notes": notes,
                "safety_tier": "safe_everyday_hoi",
            }
        )

    # Exp 1: Sim2Real Human Segmentation (DeepLabV3-ResNet50)
    exp1_data = [
        ("zeroshot_coco", 0.9114, 0.8359, 0.8720, 0.8671, 0.8061, 0.7843, 0.9046, 0.8515, "0 real, 0 synth"),
        ("leonida_synth_only", 0.9049, 0.8240, 0.8641, 0.8561, 0.8208, 0.7837, 0.8702, 0.8401, "0 real, 63 synth (zero-shot to real CORE4D)"),
        ("real_only_20", 0.9277, 0.8657, 0.9187, 0.7023, 0.7561, 0.7596, 0.6069, 0.7840, "20 real CORE4D frames"),
        ("mixed_20", 0.9283, 0.8671, 0.9130, 0.8795, 0.8268, 0.7907, 0.9103, 0.8733, "20 real + 63 synth (+17.72 pp OOD, +30.3 pp Neon Night)"),
        ("real_only_50", 0.9354, 0.8801, 0.9275, 0.7449, 0.7851, 0.7775, 0.6727, 0.8125, "50 real CORE4D frames"),
        ("mixed_50", 0.9340, 0.8776, 0.9190, 0.8650, 0.8259, 0.7906, 0.8835, 0.8713, "50 real + 63 synth (+12.01 pp OOD)"),
        ("real_only_100", 0.9382, 0.8852, 0.9292, 0.7738, 0.8080, 0.7773, 0.7240, 0.8295, "100 real CORE4D frames"),
        ("mixed_100", 0.9344, 0.8783, 0.9228, 0.8743, 0.8290, 0.7917, 0.9000, 0.8763, "100 real + 63 synth (+10.05 pp OOD, best dual-domain)"),
    ]
    for method, c_miou, c_piou, c_bf1, o_piou, o_bf1, o_sun, o_night, dual, note in exp1_data:
        add(
            f"exp1_{method}",
            "Exp 1: Sim2Real Human Segmentation",
            "DeepLabV3-ResNet50 (4-Regime Sim2Real)",
            method,
            "CORE4D_120f + Unseen_OOD_21f",
            141,
            "dual_domain_person_iou",
            dual,
            {
                "core4d_miou": c_miou,
                "core4d_person_iou": c_piou,
                "core4d_boundary_f1": c_bf1,
                "ood_person_iou": o_piou,
                "ood_boundary_f1": o_bf1,
                "ood_sunset_iou": o_sun,
                "ood_neon_night_iou": o_night,
            },
            note,
        )

    # Exp 2: Multi-Task Dense 3D Geometry Generalization (ConvNeXt-Small-FPN) — safe everyday splits
    exp2_data = [
        ("in_domain_val", 11, "depth_or_normal_only", 0.1938, 2.537, 0.7510, 0.7607, 26.14, 20.66, 52.7, None),
        ("in_domain_val", 11, "depth_normal", 0.2487, 2.872, 0.6941, 0.7113, 32.67, 28.48, 38.6, None),
        ("in_domain_val", 11, "multitask_all_DNM", 0.2705, 2.872, 0.7082, 0.7185, 34.68, 30.12, 37.3, 0.8936),
        ("cross_scene_bm08", 6, "depth_or_normal_only", 0.7702, 5.425, 0.2841, 0.3780, 38.70, 31.13, 37.4, None),
        ("cross_scene_bm08", 6, "depth_normal", 0.8815, 5.584, 0.3221, 0.3712, 47.58, 40.57, 32.2, None),
        ("cross_scene_bm08", 6, "multitask_all_DNM", 0.8208, 5.349, 0.3673, 0.3636, 47.83, 41.24, 35.3, 0.6138),
        ("sunset_bm04", 6, "depth_or_normal_only", 0.9545, 3.417, 0.3516, 0.4089, 35.97, 30.30, 35.2, None),
        ("sunset_bm04", 6, "depth_normal", 1.0959, 4.107, 0.2969, 0.3258, 36.51, 31.06, 33.7, None),
        ("sunset_bm04", 6, "multitask_all_DNM", 1.0363, 3.841, 0.3088, 0.3891, 36.19, 30.18, 37.5, 0.7430),
        ("neon_night_bm05", 6, "depth_or_normal_only", 0.4377, 14.247, 0.4064, 0.3378, 30.05, 23.43, 47.9, None),
        ("neon_night_bm05", 6, "depth_normal", 0.4629, 14.393, 0.3762, 0.3250, 34.90, 28.45, 40.9, None),
        ("neon_night_bm05", 6, "multitask_all_DNM", 0.4568, 14.804, 0.3867, 0.3132, 35.43, 27.67, 41.2, 0.7631),
        ("cross_view_ego", 13, "depth_or_normal_only", 1.2445, 6.834, 0.0950, 0.4908, 34.19, 28.53, 37.0, None),
        ("cross_view_ego", 13, "depth_normal", 1.3621, 7.453, 0.0774, 0.4706, 39.21, 33.47, 32.3, None),
        ("cross_view_ego", 13, "multitask_all_DNM", 1.3397, 7.320, 0.0693, 0.4891, 39.89, 33.26, 34.7, 0.7801),
        ("all_held_out", 62, "depth_or_normal_only", 0.5885, 5.332, 0.4370, 0.5537, 28.67, 20.65, 50.0, None),
        ("all_held_out", 62, "depth_normal", 0.6589, 5.829, 0.4061, 0.5301, 33.33, 26.13, 43.3, None),
        ("all_held_out", 62, "multitask_all_DNM", 0.6385, 5.706, 0.4241, 0.5387, 35.03, 25.97, 44.1, 0.7922),
    ]
    for sp, n, mode, absrel, rmse, d1, d1ms, nmean, nmed, n225, mpiou in exp2_data:
        add(
            f"exp2_{sp}_{mode}",
            "Exp 2: Multi-Task Dense 3D Geometry",
            "ConvNeXt-Small-FPN (Depth + Normals + Mask)",
            mode,
            sp,
            n,
            "depth_delta1_median_scaled",
            d1ms,
            {
                "abs_rel": absrel,
                "rmse_m": rmse,
                "delta1_metric": d1,
                "normal_mean_deg": nmean,
                "normal_median_deg": nmed,
                "normal_within_22_5_pct": n225,
                "mask_person_iou": mpiou,
            },
            "EGO FoV scale shift recovers 5.2x under median scaling (0.095 -> 0.491); D+N+M improves bm08 metric delta1 by +8.3 pp",
        )

    # Exp 3: Synchronized Multi-View 3D Geometry (CS2-25K Paradigm)
    exp3a_data = [
        ("1view_exo", 13, 67.36, 56.94, 44.91, 55.45, 0.00),
        ("2view_exo", 13, 12.61, 10.91, 99.28, 43.04, 0.00),
        ("2view_exo_plus_ego", 7, 19.48, 10.64, 97.11, 51.43, 19.81),
        ("4view_exo", 12, 9.65, 8.24, 99.71, 64.32, 27.77),
        ("4view_exo_plus_ego", 7, 15.88, 8.49, 97.79, 61.95, 29.89),
        ("6view_exo", 8, 9.10, 7.60, 99.48, 69.73, 37.90),
        ("6view_exo_plus_ego", 6, 8.63, 7.22, 99.59, 66.83, 34.74),
        ("8view_exo", 2, 6.36, 6.02, 100.0, 95.44, 79.25),
        ("8view_exo_plus_ego", 1, 6.76, 6.45, 100.0, 100.0, 100.0),
        ("ref_core4d_4view", 30, 10.30, 9.33, 100.0, 93.71, 74.91),
    ]
    for budget, rigs, mpjpe, med, pck5, cov, occ in exp3a_data:
        add(
            f"exp3a_{budget}",
            "Exp 3: Synchronized Multi-View 3D Geometry",
            "Part A: Multi-View 3D Skeleton Triangulation",
            budget,
            "13_calibrated_frozen_rigs",
            rigs,
            "mpjpe_3d_mm",
            mpjpe,
            {"median_err_mm": med, "pck_5cm_pct": pck5, "joint_coverage_pct": cov, "occlusion_recovery_pct": occ},
            "sigma_2d = 3.0 px with real depth-buffer occlusion",
        )
    add(
        "exp3b_depth_warp",
        "Exp 3: Synchronized Multi-View 3D Geometry",
        "Part B: Cross-View Metric Depth Warp",
        "adjacent_and_all_pairs",
        "170_synchronized_pairs",
        170,
        "adjacent_median_depth_err_cm",
        1.69,
        {"all_170_median_cm": 22.02, "within_25cm_pct": 64.4, "psnr_db": 15.75, "best_45deg_pair_cm": 0.48},
        "Calibrated cross-view metric depth warp consistency",
    )
    add(
        "exp3c_unconditioned_resnet34",
        "Exp 3: Synchronized Multi-View 3D Geometry",
        "Part C: Cross-View Pose Prediction",
        "unconditioned_resnet34",
        "132_unseen_scene_pairs",
        132,
        "mpjpe_3d_mm",
        1559.0,
        {"near_lt30deg_mm": 1880.2, "mid_30_75deg_mm": 1550.9, "wide_gt75deg_mm": 1541.5},
        "Baseline without relative SE(3) conditioning",
    )
    add(
        "exp3c_se3_film",
        "Exp 3: Synchronized Multi-View 3D Geometry",
        "Part C: Cross-View Pose Prediction",
        "se3_conditioned_film",
        "132_unseen_scene_pairs",
        132,
        "mpjpe_3d_mm",
        1258.0,
        {"near_lt30deg_mm": 1196.4, "mid_30_75deg_mm": 1291.2, "wide_gt75deg_mm": 1251.5, "delta_mm": -301.0, "delta_pct": -19.3},
        "SE(3) FiLM cuts unseen-scene cross-view 3D error by -301.0 mm (-19.3%, -36.4% near)",
    )

    # Exp 4: Production Hand Model Stress Test (SAM3 FT-1219)
    exp4_data = [
        ("overall_scored_gt", 129, 0.3806, 0.5007, 0.6672, 0.8777, 0.6573, "All visible GT hand frames"),
        ("absent_hand_fp_rate", 15, 0.0000, 0.0000, 0.0000, 1.0000, 1.0000, "0 / 15 false positives (0.0% absent FP rate)"),
        ("right_hand_only", 122, 0.5004, 0.5004, 0.6670, 0.8344, 0.6373, "Mean visibility prob 0.752"),
        ("left_hand_only", 119, 0.2799, 0.2799, 0.4374, 0.6153, 0.3685, "-22.1 pp L/R hand asymmetry exposed"),
        ("1actor_closeup_02_solo", 4, 0.8891, 0.8891, 0.9413, 0.9790, 0.9322, "Minimal Sim2Real domain gap on single close-up"),
        ("2actor_closeup_bm03", 6, 0.5417, 0.7600, 0.8637, 0.9369, 0.8350, "2-actor boardwalk close-up"),
        ("3actor_beach_bm01", 10, 0.1931, 0.4426, 0.6136, 0.9112, 0.5561, "3-actor multi-person slot saturation begins"),
        ("4actor_crowd_bm02", 8, 0.1133, 0.3136, 0.4774, 0.8539, 0.5832, "4-actor downtown crowd"),
        ("6actor_street_bm08", 8, 0.0786, 0.1173, 0.2100, 0.3242, 0.4596, "6-actor multi-person 2-slot collapse"),
        ("viewpoint_ego", 12, 0.4427, 0.5997, 0.7498, 0.9476, 0.7293, "Egocentric POV viewpoint"),
        ("viewpoint_exo", 117, 0.3691, 0.4821, 0.6506, 0.8628, 0.6499, "Exocentric viewpoint"),
        ("lighting_neon_night_bm05", 8, 0.2740, 0.5378, 0.6995, 0.8318, 0.7947, "Extreme Neon Night lighting"),
        ("motion_blur_gym_bm06", 24, 0.1533, 0.1878, 0.3162, 0.6762, 0.5494, "Far-distance dynamic motion blur"),
    ]
    for sl, n, all_iou, best_iou, dice, prec, bf1, note in exp4_data:
        add(
            f"exp4_{sl}",
            "Exp 4: Production Hand Model Stress Test (SAM3 FT-1219)",
            "Zero-Shot Diagnostic Stress Slices",
            sl,
            "144_safe_frames",
            n,
            "best_actor_iou" if sl != "absent_hand_fp_rate" else "absent_fp_rate",
            best_iou,
            {"all_hands_iou": all_iou, "best_actor_dice": dice, "precision": prec, "boundary_f1": bf1},
            note,
        )

    # Exp 5: Controlled 2x2 Causal Ablation from real JSON
    e5 = json.loads((bridge_qa / "exp5_and_counterfactual_metrics.json").read_text(encoding="utf-8"))
    pb = e5["part_b_exp5_obb_vs_mesh_causal_ablation"]
    for gkey, gdata in pb["groups"].items():
        ev = gdata["eval_unseen_ood"]
        add(
            f"exp5_group_{gkey}",
            "Exp 5: OBB vs Watertight Mesh x Raw IK vs Stage-C Causal Ablation",
            "Matched ConvNeXt-Small-FPN (Unseen Objects x Unseen HDRIs)",
            gdata["spec"]["name"],
            "unseen_soda_can_and_compact_tool_288views",
            int(ev["n_test_views"]),
            "auprc_3d",
            float(ev["auprc_3d"]),
            {
                "f1_3d": float(ev["f1_3d"]),
                "iou_2d": float(ev["iou_2d"]),
                "tip_mae_mm": float(ev["tip_mae_mm"]),
                "fcr_pen_pct": float(ev["fcr_pen_pct"]),
                "prec_3d": float(ev["prec_3d"]),
                "rec_3d": float(ev["rec_3d"]),
                "train_count": int(gdata["train_count"]),
            },
            f"Geometry={gdata['spec']['geometry']}, Physics={gdata['spec']['physics']}",
        )
    ce = pb["causal_2x2_effects"]
    add(
        "exp5_causal_synergy",
        "Exp 5: OBB vs Watertight Mesh x Raw IK vs Stage-C Causal Ablation",
        "2x2 Factorial Causal Decomposition",
        "super_additive_interaction_synergy",
        "unseen_soda_can_and_compact_tool_288views",
        288,
        "auprc_3d_total_gain_D_minus_A",
        float(ce["auprc_3d"]["delta_D_minus_A"]),
        {
            "auprc_3d_interaction_synergy": float(ce["auprc_3d"]["interaction_synergy"]),
            "f1_3d_interaction_synergy": float(ce["f1_3d"]["interaction_synergy"]),
            "iou_2d_interaction_synergy": float(ce["iou_2d"]["interaction_synergy"]),
            "tip_mae_mm_delta_D_minus_A": float(ce["tip_mae_mm"]["delta_D_minus_A"]),
            "fcr_pen_pct_delta_D_minus_A": float(ce["fcr_pen_pct"]["delta_D_minus_A"]),
            "counterfactual_cad_gain_auprc": float(ce["auprc_3d"]["delta_counterfactual_cad_aug"]),
        },
        "2.99x 3D AUPRC (0.1659 -> 0.4964), -91.1 pp penetration false-contact (100.0% -> 8.86%), 12.6x lower tip MAE (7.06 -> 0.56 mm)",
    )

    # SAPIEN V4 216-Rollout Aggregate Summary
    rep_v4 = json.loads((bridge_qa / "sapien_v4_stability_report.json").read_text(encoding="utf-8"))
    for cond, agg in rep_v4["aggregate_means"].items():
        add(
            f"sapien_v4_agg_{cond}",
            "SAPIEN 3.0.3 PhysX 240Hz Grasp Stability Audit (216 Rollouts)",
            "6 Everyday CAD Objects x 3 Stress Tests x 4 (m, mu) Regimes",
            cond,
            "native_v4_6objects_72rollouts_per_condition",
            72,
            "pass_rate_pct",
            float(agg["pass_rate_pct"]),
            {
                "drop_rate_pct": float(agg["drop_rate_pct"]),
                "max_pen_mm": float(agg["max_pen_mm"]),
                "pen_vol_cm3": float(agg["pen_vol_cm3"]),
                "fingertip_gap_mm": float(agg["fingertip_gap_mm"]),
                "active_contact_fingers": float(agg["active_contact_fingers"]),
                "ferrari_canny_eps": float(agg["ferrari_canny_eps"]),
                "median_com_drift_mm": float(agg["median_com_drift_mm"]),
                "by_stress_test": agg["by_stress_test"],
            },
            "100% safe_everyday_hoi objects only; Stage-C achieves 0.000 mm MaxPen and 87.5% overall pass rate (91.7% gravity hold)",
        )

    # Official Split Definitions
    splits = [
        ("split_long_horizon_4d", "long_horizon_4d_kinematics", 12366, "119 QA-passed 4-stage pure-native long-horizon episodes (qa_pass==True; 2 failed anti-clipping QA quarantined)"),
        ("split_multiview_dome", "multiview_dome_geometry", 1341, "120 pure-native v4mv 10-cam (2xEGO+8xEXO) domes + 7 clean v3 workshop/gym domes + 7 clean v1 bm01..06,bm08 domes (bm04/bm05 = test_cross_lighting)"),
        ("split_macro_hand_object", "macro_hand_object_3d", 3088, "120 v4mac + 3 v3mac + 70 clean mac_* 16-view <0.28 mm/px hand-object scans (restricted scans strictly excluded)"),
        ("split_sapien_physx", "sapien_physx_grasp_benchmark", 256, "216 individual v4 PhysX 240Hz rollouts + 40 counterfactual gravity regime summaries (440 rollouts) = 656 total PhysX rollouts with inline SAPIEN renders"),
        ("split_smplx_clean_legacy", "smplx_clean", 113, "Backwards-compatible v1 Track B manifest (safe_everyday_hoi only)"),
    ]
    for sid, cfg, cnt, desc in splits:
        add(
            sid,
            "Official Dataset Split & Config Definitions",
            "Leonida-4D v3.0 Public Track B (Zero Game Pixels)",
            cfg,
            "official_release_v3.0",
            cnt,
            "num_rows",
            float(cnt),
            {"config_name": cfg, "zero_game_pixels": True, "safe_everyday_hoi_only": True},
            desc,
        )

    schema = pa.schema(
        [
            ("benchmark_id", pa.string()),
            ("experiment_name", pa.string()),
            ("table_section", pa.string()),
            ("method_or_slice", pa.string()),
            ("eval_split", pa.string()),
            ("num_samples", pa.int32()),
            ("primary_metric_name", pa.string()),
            ("primary_metric_value", pa.float32()),
            ("secondary_metrics_json", pa.string()),
            ("notes", pa.string()),
            ("safety_tier", pa.string()),
        ]
    )
    n = write_parquet_with_hf_meta(rows, schema, out_parquet)
    mb = out_parquet.stat().st_size / (1024 * 1024)
    print(f"[Config 5: benchmarks_eval_splits] {n} rows -> {mb:.3f} MB")
    return {"rows": n, "size_mb": round(mb, 3)}


# =============================================================================
# Sanitized Backwards-Compatible smplx_clean + Standalone Open-Source Assets
# =============================================================================
def strip_unsafe_json_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in DROP_LEGACY_KEYS or is_restricted(str(k)):
                continue
            if k == "host":
                continue
            if isinstance(v, str) and any(re.search(pat, v) for pat in INTERNAL_LEAK_PATTERNS):
                out[k] = Path(v).name
                continue
            out[k] = strip_unsafe_json_recursive(v)
        return out
    if isinstance(obj, list):
        return [
            strip_unsafe_json_recursive(x)
            for x in obj
            if not (isinstance(x, dict) and is_restricted(json.dumps(x)))
        ]
    return obj


def stage_clean_smplx_legacy(old_smplx_dir: Path, dst_smplx_dir: Path, out_parquet: Path) -> int:
    if dst_smplx_dir.exists():
        shutil.rmtree(dst_smplx_dir)
    dst_smplx_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    meta_rows: List[Dict[str, Any]] = []
    for src in sorted(old_smplx_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(old_smplx_dir)
        # Exclude exp2_*.png if it has legacy bm07 axis label; keep all other clean assets
        if is_restricted(str(rel)) or src.name in ("exp2_depth_generalization.png", "exp2_normal_generalization.png"):
            continue
        dst = dst_smplx_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() == ".json":
            data = json.loads(src.read_text(encoding="utf-8"))
            clean_data = strip_unsafe_json_recursive(data)
            dst.write_text(json.dumps(clean_data, indent=2), encoding="utf-8")
        elif src.suffix.lower() == ".jsonl":
            clean_lines = []
            for line in src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                if is_restricted(line):
                    continue
                d = strip_unsafe_json_recursive(json.loads(line))
                clean_lines.append(json.dumps(d))
                if src.name == "metadata.jsonl":
                    meta_rows.append(d)
            dst.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
        else:
            shutil.copy2(src, dst)
        copied += 1

    # Also materialize smplx_clean as Parquet so ALL 6 repo configs share the single HF parquet builder!
    if meta_rows:
        write_smplx_clean_parquet(meta_rows, out_parquet)
    print(f"[Backwards-Compat smplx_clean] {copied} sanitized files staged + {len(meta_rows)} Parquet rows")
    return copied


def write_smplx_clean_parquet(meta_rows: List[Dict[str, Any]], out_parquet: Path) -> int:
    rows = [
        {
            "sequence": str(r.get("sequence", "")),
            "frame_id": str(r.get("frame_id", "")),
            "safety_tier": str(r.get("safety_tier", "safe_everyday_hoi")),
            "split": str(r.get("split", "train")),
            "cam_type": str(r.get("cam_type", "exo")),
            "num_actors": int(r.get("num_actors", 0)),
            "annotation_3d_path": str(r.get("annotation_3d_path", "")),
        }
        for r in meta_rows
    ]
    schema = pa.schema(
        [
            ("sequence", pa.string()),
            ("frame_id", pa.string()),
            ("safety_tier", pa.string()),
            ("split", pa.string()),
            ("cam_type", pa.string()),
            ("num_actors", pa.int32()),
            ("annotation_3d_path", pa.string()),
        ]
    )
    return write_parquet_with_hf_meta(rows, schema, out_parquet)


def stage_standalone_assets(bridge_qa: Path, showcase_video: Path, staging_root: Path) -> Dict[str, Any]:
    fig_dst = staging_root / "assets" / "figures"
    vid_dst = staging_root / "assets" / "videos"
    fig_dst.mkdir(parents=True, exist_ok=True)
    vid_dst.mkdir(parents=True, exist_ok=True)

    # Strictly verified 100% open-source / Matplotlib / SAPIEN figures (ZERO game RGB, ZERO weapons)
    clean_figures = [
        "fig_v4_sapien_grasp_stability_audit.png",
        "fig_exp5_obb_vs_mesh_contact.png",
        "fig_sapien_counterfactual_gravity.png",
        "exp1_sim2real_seg_summary.png",
        "exp3_multiview_geom_summary.png",
        "bm06_retarget_preview_grid.png",
    ]
    copied_figs = []
    for fname in clean_figures:
        p = bridge_qa / fname
        if p.exists():
            shutil.copy2(p, fig_dst / fname)
            copied_figs.append(fname)

    # Open-source SAPIEN 3.0.3 Vulkan RT + Blender AgX comparison video
    vid_out = vid_dst / "sapien_physx_grasp_stability_216rollouts.mp4"
    if showcase_video.exists():
        shutil.copy2(showcase_video, vid_out)
    else:
        raise FileNotFoundError(f"Expected open-source SAPIEN video not found: {showcase_video}")

    # Copy sanitized JSON benchmark summaries into assets/metrics/
    met_dst = staging_root / "assets" / "metrics"
    met_dst.mkdir(parents=True, exist_ok=True)
    for jname in ("sapien_v4_stability_report.json", "exp5_and_counterfactual_metrics.json"):
        src_j = bridge_qa / jname
        if src_j.exists():
            cleaned = strip_unsafe_json_recursive(json.loads(src_j.read_text(encoding="utf-8")))
            if isinstance(cleaned, dict) and "content_safety" in cleaned:
                cleaned["content_safety"] = "safe_everyday_hoi_only"
            (met_dst / jname).write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    # Copy LICENSE / DATA_LICENSE.md
    for root_f in ("DATA_LICENSE.md", "LICENSE"):
        src_f = REPO_ROOT / root_f
        if src_f.exists():
            shutil.copy2(src_f, staging_root / root_f)

    cad_count = len(list((staging_root / "assets" / "cad_meshes").glob("*.obj")))
    print(f"[Standalone Open-Source Assets] {len(copied_figs)} figures, {cad_count} watertight CAD .obj meshes, 1 SAPIEN MP4 ({vid_out.stat().st_size/1e6:.2f} MB)")
    return {"figures": copied_figs, "cad_meshes": cad_count, "video_mb": round(vid_out.stat().st_size / 1e6, 2)}


# =============================================================================
# MLCroissant 1.0 JSON-LD Generator
# =============================================================================
def write_croissant_json(staging_root: Path, stats: Dict[str, Any]) -> None:
    def file_obj(fid: str, rel_path: str, mime: str, desc: str) -> Dict[str, Any]:
        p = staging_root / rel_path
        return {
            "@type": "cr:FileObject",
            "@id": fid,
            "name": Path(rel_path).name,
            "description": desc,
            "contentUrl": rel_path,
            "encodingFormat": mime,
            "contentSize": f"{p.stat().st_size} B" if p.exists() else "0 B",
        }

    def field_def(rs_id: str, col: str, dtype: str, desc: str, file_id: str) -> Dict[str, Any]:
        return {
            "@type": "cr:Field",
            "@id": f"{rs_id}/{col}",
            "name": col,
            "description": desc,
            "dataType": dtype,
            "source": {"fileObject": {"@id": file_id}, "extract": {"column": col}},
        }

    croissant = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "citeAs": "cr:citeAs",
            "column": "cr:column",
            "conformsTo": "dct:conformsTo",
            "cr": "http://mlcommons.org/croissant/",
            "data": {"@id": "cr:data", "@type": "@json"},
            "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
            "dct": "http://purl.org/dc/terms/",
            "extract": "cr:extract",
            "field": "cr:field",
            "fileObject": "cr:fileObject",
            "fileProperty": "cr:fileProperty",
            "fileSet": "cr:fileSet",
            "format": "cr:format",
            "includes": "cr:includes",
            "isLiveDataset": "cr:isLiveDataset",
            "jsonPath": "cr:jsonPath",
            "key": "cr:key",
            "md5": "cr:md5",
            "parentField": "cr:parentField",
            "path": "cr:path",
            "recordSet": "cr:recordSet",
            "references": "cr:references",
            "regex": "cr:regex",
            "repeated": "cr:repeated",
            "replace": "cr:replace",
            "sc": "https://schema.org/",
            "separator": "cr:separator",
            "source": "cr:source",
            "subField": "cr:subField",
            "transform": "cr:transform",
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "Leonida-4D-SMPLX",
        "alternateName": "Leonida-4D v3.0 Public Track B (Zero-Game-Pixel 3D Kinematics, Contact Physics & SAPIEN PhysX Benchmark)",
        "description": (
            "100% copyright-free, zero-game-pixel, safety-filtered everyday Human-Object Interaction (HOI) 4D dataset "
            "containing calibrated 3D multi-view cameras (K, R, t), 58-joint full-body + 30 bilateral finger 3D skeletons, "
            "6-DoF tight oriented bounding boxes, 4-stage long-horizon task timelines (119 QA-passed episodes), "
            "16-view <0.28 mm/px macro hand-object scans, 656 SAPIEN 3.0.3 PhysX 240Hz grasp stability rollouts "
            "(216 v4 + 440 counterfactual gravity) with open-source Vulkan RT + Blender AgX renders and watertight parametric CAD meshes, "
            "and verified Exp 1-5 benchmark tables."
        ),
        "version": "3.0.0",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "url": "https://huggingface.co/datasets/MLGDT/Leonida-4D-SMPLX",
        "creator": {"@type": "Organization", "name": "Leonida-4D Authors (MLGDT)"},
        "keywords": [
            "4D Human-Object Interaction",
            "Dexterous Manipulation",
            "SMPL-X",
            "MANO",
            "SAPIEN PhysX",
            "Multi-View 3D Pose",
            "Contact Physics",
            "Sim2Real",
        ],
        "distribution": [
            file_obj("pq_long_horizon", "data/long_horizon_4d_kinematics/train-00000-of-00001.parquet", "application/x-parquet", "119 QA-passed 4-stage long-horizon 4D HOI kinematic frames"),
            file_obj("pq_multiview_dome", "data/multiview_dome_geometry/train-00000-of-00001.parquet", "application/x-parquet", "Calibrated 2xEGO + 8xEXO multi-view dome 3D geometry frames"),
            file_obj("pq_macro_hand_object", "data/macro_hand_object_3d/train-00000-of-00001.parquet", "application/x-parquet", "16-view <0.28 mm/px macro hand-object 3D scans"),
            file_obj("pq_sapien_physx", "data/sapien_physx_grasp_benchmark/train-00000-of-00001.parquet", "application/x-parquet", "656 SAPIEN 3.0.3 PhysX 240Hz grasp stability rollouts with inline Vulkan RT renders"),
            file_obj("pq_benchmarks", "data/benchmarks_eval_splits/train-00000-of-00001.parquet", "application/x-parquet", "Verified Exp 1-5 benchmark tables and official split definitions"),
            file_obj("pq_smplx_clean", "data/smplx_clean/train-00000-of-00001.parquet", "application/x-parquet", "Backwards-compatible v1 Track B 3D metadata manifest in Parquet format"),
            {
                "@type": "cr:FileSet",
                "@id": "cad_meshes_obj",
                "name": "Watertight Parametric CAD Meshes",
                "description": "11 open-source watertight parametric everyday CAD object meshes (.obj)",
                "includes": "assets/cad_meshes/*.obj",
                "encodingFormat": "model/obj",
            },
            file_obj("sapien_video_mp4", "assets/videos/sapien_physx_grasp_stability_216rollouts.mp4", "video/mp4", "Open-source SAPIEN 3.0.3 Vulkan RT + Blender AgX 216-rollout comparison video"),
        ],
        "recordSet": [
            {
                "@type": "cr:RecordSet",
                "@id": "long_horizon_4d_kinematics",
                "name": "long_horizon_4d_kinematics",
                "description": f"{stats['long_horizon_4d_kinematics']['rows']} calibrated frames across {stats['long_horizon_4d_kinematics']['episodes_passed']} QA-passed 4-stage everyday HOI episodes",
                "field": [
                    field_def("long_horizon_4d_kinematics", "episode_id", "sc:Text", "Unique episode identifier", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "frame_idx", "sc:Integer", "0-based frame index within episode", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "view_type", "sc:Text", "Camera viewpoint type (ego or exo)", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "pipeline_name", "sc:Text", "4-stage everyday HOI task pipeline", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "lighting", "sc:Text", "Lighting/weather condition", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "stage_idx", "sc:Integer", "Atomic stage index (1-4 sequential, 5-6 milestone multi-view)", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "stage_label", "sc:Text", "Atomic everyday task stage label", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "reproj_err_px", "sc:Float", "Median 3D-to-2D bone reprojection error (px)", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "wall_clip_ratio", "sc:Float", "Episode anti-clipping QA wall-clip ratio", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "camera_K_json", "sc:Text", "Camera intrinsics K and resolution JSON", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "camera_RT_json", "sc:Text", "Camera extrinsics world_to_view and view_to_clip JSON", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "skeletons_58joint_3d_json", "sc:Text", "58-joint full-body + 30 bilateral finger 3D skeleton JSON", "pq_long_horizon"),
                    field_def("long_horizon_4d_kinematics", "objects_6dof_obb_json", "sc:Text", "6-DoF tight OBB and hand-object distance JSON", "pq_long_horizon"),
                ],
            },
            {
                "@type": "cr:RecordSet",
                "@id": "multiview_dome_geometry",
                "name": "multiview_dome_geometry",
                "description": f"{stats['multiview_dome_geometry']['rows']} calibrated multi-view 2xEGO+8xEXO dome frames across {stats['multiview_dome_geometry']['sequences']} sequences",
                "field": [
                    field_def("multiview_dome_geometry", "sequence_id", "sc:Text", "Multi-view dome sequence ID", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "rig_type", "sc:Text", "Dome camera rig layout (e01_04, cube15, multi_cam_dome)", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "view_type", "sc:Text", "ego or exo camera", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "reproj_err_px", "sc:Float", "Median 3D-to-2D bone reprojection error (px)", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "camera_K_json", "sc:Text", "Camera intrinsics JSON", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "camera_RT_json", "sc:Text", "Camera extrinsics JSON", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "skeletons_58joint_3d_json", "sc:Text", "58-joint 3D skeleton JSON", "pq_multiview_dome"),
                    field_def("multiview_dome_geometry", "objects_6dof_obb_json", "sc:Text", "6-DoF tight OBB JSON", "pq_multiview_dome"),
                ],
            },
            {
                "@type": "cr:RecordSet",
                "@id": "macro_hand_object_3d",
                "name": "macro_hand_object_3d",
                "description": f"{stats['macro_hand_object_3d']['rows']} 16-view <0.28 mm/px macro hand-object frames across {stats['macro_hand_object_3d']['scans']} scans",
                "field": [
                    field_def("macro_hand_object_3d", "scan_id", "sc:Text", "Macro scan ID", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "azimuth_deg", "sc:Float", "Turntable azimuth angle (deg)", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "elevation_deg", "sc:Float", "Turntable elevation angle (deg)", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "mm_per_px", "sc:Float", "Spatial resolution at object distance (mm/px)", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "min_hand_obj_dist_mm", "sc:Float", "Closest hand-object distance (mm)", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "skeletons_58joint_3d_json", "sc:Text", "58-joint 3D skeleton JSON", "pq_macro_hand_object"),
                    field_def("macro_hand_object_3d", "objects_6dof_obb_json", "sc:Text", "6-DoF tight OBB JSON", "pq_macro_hand_object"),
                ],
            },
            {
                "@type": "cr:RecordSet",
                "@id": "sapien_physx_grasp_benchmark",
                "name": "sapien_physx_grasp_benchmark",
                "description": f"{stats['sapien_physx_grasp_benchmark']['rows']} benchmark rows covering {stats['sapien_physx_grasp_benchmark']['total_physx_rollouts']} SAPIEN 3.0.3 PhysX 240Hz rollouts with inline Vulkan RT renders",
                "field": [
                    field_def("sapien_physx_grasp_benchmark", "benchmark_suite", "sc:Text", "v4_grasp_stability_216 or counterfactual_gravity_440", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "object_id", "sc:Text", "Everyday CAD object ID", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "condition", "sc:Text", "Grasp optimization condition", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "stress_test", "sc:Text", "PhysX dynamic stress test", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "max_pen_mm", "sc:Float", "Maximum MANO-object penetration depth (mm)", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "ferrari_canny_eps", "sc:Float", "6D Ferrari-Canny force-closure margin", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "pass_rate_pct", "sc:Float", "PhysX grasp stability pass rate (%)", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "preview_image", "sc:ImageObject", "Open-source SAPIEN 3.0.3 Vulkan RT + AgX render", "pq_sapien_physx"),
                    field_def("sapien_physx_grasp_benchmark", "sdf_heatmap_image", "sc:ImageObject", "Open-source 3D Exact-SDF hand-object contact heatmap", "pq_sapien_physx"),
                ],
            },
            {
                "@type": "cr:RecordSet",
                "@id": "benchmarks_eval_splits",
                "name": "benchmarks_eval_splits",
                "description": f"{stats['benchmarks_eval_splits']['rows']} verified Exp 1-5 benchmark results and official split definitions",
                "field": [
                    field_def("benchmarks_eval_splits", "benchmark_id", "sc:Text", "Unique benchmark result ID", "pq_benchmarks"),
                    field_def("benchmarks_eval_splits", "experiment_name", "sc:Text", "Experiment title", "pq_benchmarks"),
                    field_def("benchmarks_eval_splits", "method_or_slice", "sc:Text", "Model regime or diagnostic slice", "pq_benchmarks"),
                    field_def("benchmarks_eval_splits", "primary_metric_name", "sc:Text", "Primary evaluation metric", "pq_benchmarks"),
                    field_def("benchmarks_eval_splits", "primary_metric_value", "sc:Float", "Verified metric value", "pq_benchmarks"),
                ],
            },
        ],
    }
    out_p = staging_root / "croissant.json"
    out_p.write_text(json.dumps(croissant, indent=2), encoding="utf-8")
    print(f"[MLCroissant 1.0] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB)")


# =============================================================================
# Mandatory Pre-Upload Safety & Compliance Audit
# =============================================================================
def run_safety_audit(staging_root: Path) -> Dict[str, Any]:
    violations: List[str] = []
    files = [p for p in staging_root.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    policy_docs = {"README.md", "DATA_LICENSE.md", "LICENSE"}
    leak_re = re.compile("|".join(f"(?:{p})" for p in INTERNAL_LEAK_PATTERNS))
    kw_re = re.compile("|".join(re.escape(k) for k in RESTRICTED_KEYWORDS), re.IGNORECASE)

    # 1. File-path & extension checks (NO game RGB/depth/normal PNGs, NO .exe/.dll)
    forbidden_exts = {".exe", ".dll", ".asi", ".rpf", ".yft", ".ydr", ".ytd", ".npy", ".exr", ".hdr"}
    for f in files:
        rel = str(f.relative_to(staging_root)).replace("\\", "/")
        if f.suffix.lower() in forbidden_exts:
            violations.append(f"FORBIDDEN_EXT: {rel}")
        if is_restricted(rel):
            violations.append(f"RESTRICTED_PATH: {rel}")

        # 2. Text / JSON / JSONL content scan
        if f.suffix.lower() in (".json", ".jsonl", ".txt", ".md", ".yaml", ".yml"):
            txt = f.read_text(encoding="utf-8", errors="ignore")
            m_leak = leak_re.search(txt)
            if m_leak:
                violations.append(f"INTERNAL_LEAK({m_leak.group(0)}): {rel}")
            if f.name not in policy_docs:
                m_kw = kw_re.search(txt)
                if m_kw:
                    violations.append(f"RESTRICTED_CONTENT({m_kw.group(0)}): {rel}")

        # 3. Parquet full-table scan across ALL string columns (compiled regex for speed)
        if f.suffix.lower() == ".parquet":
            tbl = pq.read_table(f)
            for col_name in tbl.column_names:
                col_type = tbl.schema.field(col_name).type
                if pa.types.is_string(col_type) or pa.types.is_large_string(col_type):
                    vals = tbl[col_name].to_pylist()
                    joined = "\n".join(v for v in vals if v)
                    if kw_re.search(joined):
                        for row_i, v in enumerate(vals):
                            if v:
                                mk = kw_re.search(v)
                                if mk:
                                    violations.append(f"PARQUET_RESTRICTED({mk.group(0)}): {rel}[{row_i}].{col_name}")
                    if leak_re.search(joined):
                        for row_i, v in enumerate(vals):
                            if v:
                                ml = leak_re.search(v)
                                if ml:
                                    violations.append(f"PARQUET_LEAK({ml.group(0)}): {rel}[{row_i}].{col_name}")

    total_mb = total_bytes / (1024 * 1024)
    if total_mb > 500.0:
        violations.append(f"SIZE_EXCEEDS_500MB: {total_mb:.2f} MB")

    report = {
        "files_scanned": len(files),
        "total_size_mb": round(total_mb, 2),
        "violations_count": len(violations),
        "violations_sample": violations[:30],
        "pass": len(violations) == 0,
    }
    print(f"[SAFETY AUDIT] files={len(files)}, total={total_mb:.2f} MB, violations={len(violations)}")
    if violations:
        for v in violations[:25]:
            print("  VIOLATION:", v)
        raise RuntimeError(f"Pre-upload safety audit FAILED with {len(violations)} violations!")
    print("[SAFETY AUDIT PASSED] ZERO game pixels, ZERO weapons/combat, ZERO internal leaks!")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Package Leonida-4D v3.0 Multi-Config Parquet + MLCroissant for HuggingFace")
    ap.add_argument("--mv-bench-root", type=Path, default=Path(r"D:\GTA6-MV-Bench"))
    ap.add_argument("--rc-root", type=Path, default=Path(r"E:\Games\GTA6-VIctory\ResearchCapture"))
    ap.add_argument(
        "--showcase-video",
        type=Path,
        default=Path(r"C:\Users\admin\Desktop\Showcase\02_公司\07_GTA6-MV-Bench_多视角数据采集\videos\03_SAPIEN物理抓取稳定性与防穿模对比_PhysX_Grasp_Stability.mp4"),
    )
    ap.add_argument("--old-smplx", type=Path, default=REPO_ROOT / "hf_release_staging" / "track_b_smplx_clean" / "smplx_clean")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "hf_release_staging_v3")
    ap.add_argument("--hf-card", type=Path, default=REPO_ROOT / "hf_dataset_card" / "README.md")
    ap.add_argument("--refresh-meta-only", action="store_true", help="Keep existing heavy Parquet configs 1-4 and refresh config 5, assets/metrics, README, croissant, and full safety audit")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data_dir = out / "data"
    stats: Dict[str, Any] = {}
    if args.refresh_meta_only:
        stats["standalone_assets"] = stage_standalone_assets(args.rc_root / "bridge_qa", args.showcase_video, out)
        stats["long_horizon_4d_kinematics"] = {
            "rows": pq.ParquetFile(data_dir / "long_horizon_4d_kinematics" / "train-00000-of-00001.parquet").metadata.num_rows,
            "episodes_passed": 119,
            "episodes_skipped": 2,
            "size_mb": round((data_dir / "long_horizon_4d_kinematics" / "train-00000-of-00001.parquet").stat().st_size / (1024 * 1024), 2),
        }
        stats["multiview_dome_geometry"] = {
            "rows": pq.ParquetFile(data_dir / "multiview_dome_geometry" / "train-00000-of-00001.parquet").metadata.num_rows,
            "sequences": 134,
            "size_mb": round((data_dir / "multiview_dome_geometry" / "train-00000-of-00001.parquet").stat().st_size / (1024 * 1024), 2),
        }
        stats["macro_hand_object_3d"] = {
            "rows": pq.ParquetFile(data_dir / "macro_hand_object_3d" / "train-00000-of-00001.parquet").metadata.num_rows,
            "scans": 193,
            "size_mb": round((data_dir / "macro_hand_object_3d" / "train-00000-of-00001.parquet").stat().st_size / (1024 * 1024), 2),
        }
        stats["sapien_physx_grasp_benchmark"] = {
            "rows": pq.ParquetFile(data_dir / "sapien_physx_grasp_benchmark" / "train-00000-of-00001.parquet").metadata.num_rows,
            "v4_rollouts": 216,
            "cf_summary_rows": 40,
            "total_physx_rollouts": 656,
            "size_mb": round((data_dir / "sapien_physx_grasp_benchmark" / "train-00000-of-00001.parquet").stat().st_size / (1024 * 1024), 2),
        }
        stats["benchmarks_eval_splits"] = build_config_benchmarks(
            args.rc_root / "bridge_qa",
            data_dir / "benchmarks_eval_splits" / "train-00000-of-00001.parquet",
        )
        meta_p = out / "smplx_clean" / "metadata.jsonl"
        meta_rows = [json.loads(l) for l in meta_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        write_smplx_clean_parquet(meta_rows, data_dir / "smplx_clean" / "train-00000-of-00001.parquet")
        stats["smplx_clean_files"] = len([p for p in (out / "smplx_clean").rglob("*") if p.is_file()])
        stats["smplx_clean_rows"] = len(meta_rows)
    else:
        if data_dir.exists():
            shutil.rmtree(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        stats["standalone_assets"] = stage_standalone_assets(args.rc_root / "bridge_qa", args.showcase_video, out)
        stats["long_horizon_4d_kinematics"] = build_config_long_horizon(
            args.mv_bench_root / "episodes",
            data_dir / "long_horizon_4d_kinematics" / "train-00000-of-00001.parquet",
        )
        stats["multiview_dome_geometry"] = build_config_multiview_dome(
            args.mv_bench_root / "dataset",
            args.rc_root / "dataset",
            data_dir / "multiview_dome_geometry" / "train-00000-of-00001.parquet",
        )
        stats["macro_hand_object_3d"] = build_config_macro_hand_object(
            args.mv_bench_root / "macro_scans",
            data_dir / "macro_hand_object_3d" / "train-00000-of-00001.parquet",
        )
        stats["sapien_physx_grasp_benchmark"] = build_config_sapien_physx(
            args.rc_root / "bridge_qa",
            out / "assets",
            data_dir / "sapien_physx_grasp_benchmark" / "train-00000-of-00001.parquet",
        )
        stats["benchmarks_eval_splits"] = build_config_benchmarks(
            args.rc_root / "bridge_qa",
            data_dir / "benchmarks_eval_splits" / "train-00000-of-00001.parquet",
        )
        stats["smplx_clean_files"] = stage_clean_smplx_legacy(
            args.old_smplx, out / "smplx_clean", data_dir / "smplx_clean" / "train-00000-of-00001.parquet"
        )

    # Copy Dataset Card README.md into staging root
    if args.hf_card.exists():
        shutil.copy2(args.hf_card, out / "README.md")

    write_croissant_json(out, stats)
    audit = run_safety_audit(out)
    stats["safety_audit"] = audit
    (out / "release_v3_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== PACKAGE COMPLETE ===")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
