#!/usr/bin/env python3
"""
Export GTA VI dynamic 58-joint 3D skeleton trajectories (full body + bilateral 5-finger hands)
into clean .npz packages ready for HandRender SMPL-X / MANO retargeting.
"""
import json
import sys
from pathlib import Path
import numpy as np

DATASET_ROOT = Path(r".\capture_runtime\dataset")
EXPORT_ROOT = DATASET_ROOT / "smplx_motion_export"

BONE_ORDER = [
    "SKEL_ROOT", "SKEL_PELVIS", "SKEL_SPINE_ROOT",
    "SKEL_SPINE0", "SKEL_SPINE1", "SKEL_SPINE2", "SKEL_SPINE3", "SKEL_SPINE4", "SKEL_SPINE5",
    "SKEL_NECK0", "SKEL_NECK1", "SKEL_NECK2", "SKEL_HEAD",
    "SKEL_L_CLAVICLE", "SKEL_L_UPPERARM", "SKEL_L_FOREARM", "SKEL_L_HAND",
    "SKEL_R_CLAVICLE", "SKEL_R_UPPERARM", "SKEL_R_FOREARM", "SKEL_R_HAND",
    "SKEL_L_THIGH", "SKEL_L_CALF", "SKEL_L_FOOT", "SKEL_L_TOE0",
    "SKEL_R_THIGH", "SKEL_R_CALF", "SKEL_R_FOOT", "SKEL_R_TOE0",
    "SKEL_L_FINGER00", "SKEL_L_FINGER01", "SKEL_L_FINGER02",
    "SKEL_L_FINGER10", "SKEL_L_FINGER11", "SKEL_L_FINGER12",
    "SKEL_L_FINGER20", "SKEL_L_FINGER21", "SKEL_L_FINGER22",
    "SKEL_L_FINGER30", "SKEL_L_FINGER31", "SKEL_L_FINGER32",
    "SKEL_L_FINGER40", "SKEL_L_FINGER41", "SKEL_L_FINGER42",
    "SKEL_R_FINGER00", "SKEL_R_FINGER01", "SKEL_R_FINGER02",
    "SKEL_R_FINGER10", "SKEL_R_FINGER11", "SKEL_R_FINGER12",
    "SKEL_R_FINGER20", "SKEL_R_FINGER21", "SKEL_R_FINGER22",
    "SKEL_R_FINGER30", "SKEL_R_FINGER31", "SKEL_R_FINGER32",
    "SKEL_R_FINGER40", "SKEL_R_FINGER41", "SKEL_R_FINGER42",
]


def export_sequence(seq_name: str, prefix_filter: str = "dyn_"):
    ann_dir = DATASET_ROOT / seq_name / "annotations"
    if not ann_dir.exists():
        return None
    files = sorted(p for p in ann_dir.glob("*.json") if (not prefix_filter or p.name.startswith(prefix_filter)))
    if len(files) < 4:
        return None

    # Collect per-role trajectories
    by_role = {}
    timestamps = []
    for fi, fp in enumerate(files):
        ann = json.loads(fp.read_text(encoding="utf-8"))
        timestamps.append(fi / 20.0)  # ~60fps / stride 3 = 20 Hz
        for actor in ann.get("actors", []):
            cid = int(actor.get("instance_id", 0))
            if cid <= 0 or cid >= 100:
                continue
            role = actor.get("role", f"actor_{cid}")
            by_role.setdefault(role, []).append((fi, actor))

    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    exported = []
    T = len(files)
    J = len(BONE_ORDER)
    for role, entries in by_role.items():
        if len(entries) < 4:
            continue
        world_xyz = np.full((T, J, 3), np.nan, dtype=np.float32)
        local_rot = np.full((T, J, 3), np.nan, dtype=np.float32)
        valid_mask = np.zeros((T, J), dtype=bool)
        root_pos = np.full((T, 3), np.nan, dtype=np.float32)
        heading = np.zeros((T,), dtype=np.float32)
        for fi, actor in entries:
            wp = actor.get("world_pos")
            if wp:
                root_pos[fi] = wp
            heading[fi] = float(actor.get("heading_rad", 0.0))
            bones = actor.get("bones", {})
            for ji, bname in enumerate(BONE_ORDER):
                b = bones.get(bname)
                if b and b.get("world"):
                    world_xyz[fi, ji] = b["world"]
                    valid_mask[fi, ji] = True
                if b and b.get("local_rot"):
                    local_rot[fi, ji] = b["local_rot"]
        out_path = EXPORT_ROOT / f"{seq_name}__{role}.npz"
        np.savez_compressed(
            out_path,
            sequence=np.array(seq_name),
            role=np.array(role),
            bone_names=np.array(BONE_ORDER),
            timestamps_s=np.array(timestamps, dtype=np.float32),
            world_xyz_m=world_xyz,
            local_rot_rad=local_rot,
            valid_mask=valid_mask,
            root_pos_m=root_pos,
            heading_rad=heading,
        )
        exported.append({"file": str(out_path), "seq": seq_name, "role": role, "frames": T, "valid_bones_mean": round(float(valid_mask.sum(1).mean()), 1)})
        print(f"[MOTION EXPORT OK] {out_path.name}: T={T}, mean_valid_bones={valid_mask.sum(1).mean():.1f}")
    return exported


def main():
    all_exp = []
    for seq, pref in [
        ("bm06_gym_duo_dynamic_motion", "dyn_"),
        ("bm07_street_combat_overcast", "dyn_"),
        ("04_solo_dynamic_dance", "f"),
    ]:
        res = export_sequence(seq, pref)
        if res:
            all_exp.extend(res)
    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (EXPORT_ROOT / "motion_export_manifest.json").write_text(json.dumps(all_exp, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
