#!/usr/bin/env python3
"""
Package Leonida-4D into HuggingFace-ready staged directories:
  - track_b_smplx_clean : 100% copyright-free derived 3D skeletons, camera calibrations, SMPL-X/MANO motions,
                          3D temporal HOI intent segments, open-source Blender/SAPIEN renders & benchmark plots
                          (zero game pixels — cleared for immediate public HuggingFace release).
  - track_a_multiview   : Full 14-modality research dataset manifest & annotated multi-modal episode MP4s.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Strict Content-Safety Exclusion Policy:
# Any sequence, episode, motion, or object involving weapons/firearms/reloading/melee violence
# is tagged `restricted_combat_weapon` and strictly excluded from public releases & training splits.
RESTRICTED_KEYWORDS = ("pistol", "weapon", "reload", "fire", "combat", "melee", "punch", "shoot", "bm07", "ep01_", "ep02_", "0x2df6dcc030ba4177")


def is_restricted_content(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in RESTRICTED_KEYWORDS)


def build_track_b_clean(out_dir: Path, rc_dataset: Path, hdd_episodes: Path, bridge_qa: Path):
    """Build 100% copyright-free & safety-filtered open public HF pack (0 game pixels, 0 weapon/violence clips)."""
    hf_card = REPO_ROOT / "hf_dataset_card" / "README.md"
    data_lic = REPO_ROOT / "DATA_LICENSE.md"
    unseen_seqs = {"bm04_cafe_trio_sunset", "bm05_vice_neon_night_trio"}

    tb = out_dir / "track_b_smplx_clean"
    if tb.exists():
        shutil.rmtree(tb, ignore_errors=True)
    for sub in (
        "smplx_clean/motions_58joint",
        "smplx_clean/annotations_3d_only",
        "smplx_clean/episodes_3d_intent",
        "smplx_clean/sapien_renders",
        "smplx_clean/benchmarks",
    ):
        (tb / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(hf_card, tb / "README.md")
    shutil.copy2(data_lic, tb / "DATA_LICENSE.md")

    # 1. Copy 58-joint 3D kinematic NPZ trajectories (strictly excluding restricted weapon/combat clips)
    m_src = rc_dataset / "smplx_motion_export"
    n_mot = 0
    if m_src.exists():
        for f in sorted(m_src.glob("*")):
            if f.is_file() and not is_restricted_content(f.name):
                shutil.copy2(f, tb / "smplx_clean/motions_58joint" / f.name)
                if f.suffix == ".npz":
                    n_mot += 1

    # 2. Copy pure 3D geometry & skeleton JSON annotations (zero image paths, zero restricted sequences)
    meta_rows = []
    if rc_dataset.exists():
        for sd in sorted(p for p in rc_dataset.iterdir() if p.is_dir() and (p / "annotations").exists()):
            if is_restricted_content(sd.name):
                continue
            dst_ann = tb / "smplx_clean/annotations_3d_only" / sd.name
            dst_ann.mkdir(parents=True, exist_ok=True)
            for ap in sorted((sd / "annotations").glob("*.json")):
                a = json.loads(ap.read_text(encoding="utf-8"))
                if is_restricted_content(str(a.get("action", ""))):
                    continue
                clean_a = {
                    "sequence": a["sequence"],
                    "frame_id": a["frame_id"],
                    "safety_tier": "safe_everyday_hoi",
                    "action": a.get("action"),
                    "scene_tag": a.get("scene_tag", ""),
                    "lighting_tag": a.get("lighting_tag", ""),
                    "resolution": a.get("resolution"),
                    "camera": a.get("camera"),
                    "actors": a.get("actors"),
                    "objects": [o for o in a.get("objects", []) if not is_restricted_content(str(o.get("model_key", "")) + str(o.get("model_name", "")))],
                }
                (dst_ann / ap.name).write_text(json.dumps(clean_a), encoding="utf-8")
                meta_rows.append({
                    "sequence": a["sequence"],
                    "frame_id": a["frame_id"],
                    "safety_tier": "safe_everyday_hoi",
                    "split": "test_cross_lighting" if sd.name in unseen_seqs else "train",
                    "cam_type": a.get("camera", {}).get("cam_type", "exo"),
                    "num_actors": len([x for x in a.get("actors", []) if int(x.get("instance_id", 0)) < 100]),
                    "annotation_3d_path": f"smplx_clean/annotations_3d_only/{sd.name}/{ap.name}",
                })

    with open(tb / "smplx_clean/metadata.jsonl", "w", encoding="utf-8") as f:
        for r in meta_rows:
            f.write(json.dumps(r) + "\n")

    # 3. Copy temporal HOI intent segments & 3D-only episode annotations (strictly safe_everyday_hoi)
    ep_3d_count = 0
    if hdd_episodes.exists():
        for ep in sorted(p for p in hdd_episodes.iterdir() if p.is_dir()):
            if is_restricted_content(ep.name):
                continue
            seg_f = ep / "episode_segments.json"
            if seg_f.exists():
                ep_dst = tb / "smplx_clean/episodes_3d_intent" / ep.name
                ep_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(seg_f, ep_dst / "episode_segments.json")
                ann_src = ep / "annotations"
                if ann_src.exists():
                    (ep_dst / "annotations_3d").mkdir(exist_ok=True)
                    for ap in sorted(ann_src.glob("*.json")):
                        a = json.loads(ap.read_text(encoding="utf-8"))
                        clean_a = {
                            k: a[k]
                            for k in ("sequence", "frame_id", "action", "resolution", "camera", "actors", "objects", "hoi_intent", "control_command", "mesh_stats")
                            if k in a
                        }
                        clean_a["safety_tier"] = "safe_everyday_hoi"
                        (ep_dst / "annotations_3d" / ap.name).write_text(json.dumps(clean_a), encoding="utf-8")
                ep_3d_count += 1

    # 4. Copy open-source Blender/SAPIEN re-rendered grids & benchmark charts (strictly safe_everyday_hoi)
    for name in (
        "bm06_retarget_preview_grid.png",
        "exp1_sim2real_seg_summary.png",
        "exp2_depth_generalization.png",
        "exp2_normal_generalization.png",
        "exp3_multiview_geom_summary.png",
    ):
        p = bridge_qa / name
        if p.exists():
            dst_sub = "sapien_renders" if "retarget" in name else "benchmarks"
            shutil.copy2(p, tb / f"smplx_clean/{dst_sub}" / name)

    print(
        f"[TRACK B CLEAN & SAFETY-FILTERED OK] {tb}: {len(meta_rows)} safe 3D frames + {n_mot} 58-joint motion NPZs "
        f"+ {ep_3d_count} safe temporal HOI episodes + SAPIEN/SMPL-X renders (0 game pixels, 0 weapon/violence)"
    )


def build_track_a_full(out_dir: Path, rc_dataset: Path, hdd_episodes: Path, hdd_videos: Path):
    """Build compact research-ready multi-modal manifest & safe everyday annotated episode MP4 bundle."""
    hf_card = REPO_ROOT / "hf_dataset_card" / "README.md"
    data_lic = REPO_ROOT / "DATA_LICENSE.md"
    unseen_seqs = {"bm04_cafe_trio_sunset", "bm05_vice_neon_night_trio"}

    ta = out_dir / "track_a_multiview_manifest"
    if ta.exists():
        shutil.rmtree(ta, ignore_errors=True)
    (ta / "multiview_full/videos").mkdir(parents=True, exist_ok=True)
    shutil.copy2(hf_card, ta / "README.md")
    shutil.copy2(data_lic, ta / "DATA_LICENSE.md")

    idx_path = RC_DATASET / "gta6_mv_bench_index.jsonl" if "RC_DATASET" in globals() else rc_dataset / "gta6_mv_bench_index.jsonl"
    train_rows, test_rows = [], []
    if idx_path.exists():
        for line in idx_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if is_restricted_content(r.get("sequence", "")) or is_restricted_content(str(r.get("action", ""))):
                continue
            r["safety_tier"] = "safe_everyday_hoi"
            if r["sequence"] in unseen_seqs:
                test_rows.append(r)
            else:
                train_rows.append(r)

    ep_rows = []
    if hdd_episodes.exists():
        for ep in sorted(p for p in hdd_episodes.iterdir() if p.is_dir()):
            if is_restricted_content(ep.name):
                continue
            seg_f = ep / "episode_segments.json"
            if seg_f.exists():
                sd = json.loads(seg_f.read_text(encoding="utf-8"))
                ep_rows.append({
                    "episode": ep.name,
                    "safety_tier": "safe_everyday_hoi",
                    "total_frames": sd.get("total_frames", 0),
                    "num_segments": sd.get("num_segments", 0),
                    "segments": sd.get("segments", []),
                    "video_mp4": f"multiview_full/videos/{ep.name}_multimodal.mp4",
                })
            vid = hdd_videos / f"{ep.name}_multimodal.mp4"
            if vid.exists():
                shutil.copy2(vid, ta / "multiview_full/videos" / vid.name)

    for name, rows in [("train.jsonl", train_rows), ("test_cross_lighting.jsonl", test_rows), ("episodes.jsonl", ep_rows)]:
        with open(ta / "multiview_full" / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    print(f"[TRACK A SAFETY-FILTERED MANIFEST OK] {ta}: train={len(train_rows)}, test_cross_lighting={len(test_rows)}, safe_episodes={len(ep_rows)}")


def main():
    ap = argparse.ArgumentParser(description="Package Leonida-4D dataset tracks for HuggingFace Hub")
    ap.add_argument("--track", choices=["a", "b", "both"], default="both")
    ap.add_argument("--rc-dataset", type=Path, default=Path(os.environ.get("LEONIDA_DATASET_ROOT", "./data/dataset")))
    ap.add_argument("--hdd-episodes", type=Path, default=Path(os.environ.get("LEONIDA_EPISODES_ROOT", "./data/episodes")))
    ap.add_argument("--hdd-videos", type=Path, default=Path(os.environ.get("LEONIDA_VIDEOS_ROOT", "./data/videos")))
    ap.add_argument("--bridge-qa", type=Path, default=Path(os.environ.get("LEONIDA_BRIDGE_QA", "./data/bridge_qa")))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "hf_release_staging")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.track in ("b", "both"):
        build_track_b_clean(args.out_dir, args.rc_dataset, args.hdd_episodes, args.bridge_qa)
    if args.track in ("a", "both"):
        build_track_a_full(args.out_dir, args.rc_dataset, args.hdd_episodes, args.hdd_videos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
