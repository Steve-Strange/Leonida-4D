#!/usr/bin/env python3
r"""
Leonida-4D v5.0 Route C — Live Gameplay / Mission / Shop Shadow Capture Decoder.

Scans D:\GTA6-MV-Bench\shadow_raw\shadow_* for all recorded live gameplay clips
(F6 60-frame continuous bursts, F7 10-cam 2xEGO+8xEXO freeze-snaps, F8 auto-20s clips):
  1. Decodes all 14 G-Buffer modalities + 58-joint 3D skeletons + 6-DoF objects + exact projection QA
     into D:\GTA6-MV-Bench\episodes\<clip_id>\
  2. For F7 `shadow_sync10_*` clips, ALSO registers a copy in D:\GTA6-MV-Bench\dataset\<clip_id>\
     and appends rows to the multi-view index!
  3. Renders a 1080p 8-panel multi-modal MP4 into D:\GTA6-MV-Bench\videos\<clip_id>_multimodal.mp4
  4. Runs build_desktop_showcase.py so all new live gameplay/mission clips immediately appear in
     the 50901 Desktop Showcase!
"""
import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from process_dataset import process_sequence
from render_multimodal_video import build_episode_video
from run_continuous_capture import append_index_rows
from run_v50_living_world_and_shared_anchor import audit_v50_episode

RC_ROOT = Path(r"E:\Games\GTA6-VIctory\ResearchCapture")
HDD_ROOT = Path(r"D:\GTA6-MV-Bench")
SHADOW_RAW = HDD_ROOT / "shadow_raw"
HDD_EPISODES = HDD_ROOT / "episodes"
HDD_DATASET = HDD_ROOT / "dataset"
HDD_VIDEOS = HDD_ROOT / "videos"


def decode_one_shadow_clip(raw_dir: Path, keep_raw: bool, force: bool, index_sync10: bool) -> dict:
    t0 = time.time()
    clip_id = raw_dir.name
    dst_ep = HDD_EPISODES / clip_id
    mp4_path = HDD_VIDEOS / f"{clip_id}_multimodal.mp4"

    if dst_ep.exists() and (dst_ep / "annotations").exists() and not force:
        return {"clip_id": clip_id, "skipped": True}

    gpu_files = sorted(raw_dir.glob("*_gpu.json"))
    if not gpu_files:
        return {"clip_id": clip_id, "skipped": True, "reason": "no_gpu_json"}

    summary = process_sequence(raw_dir, HDD_EPISODES)
    qa = audit_v50_episode(dst_ep, family="live_shadow_gameplay", meta_extra={"source": "route_c_shadow"})

    is_sync10 = "sync10" in clip_id
    if is_sync10 and index_sync10:
        dst_mv = HDD_DATASET / clip_id
        if dst_mv.exists():
            shutil.rmtree(dst_mv, ignore_errors=True)
        shutil.copytree(dst_ep, dst_mv)
        try:
            append_index_rows(dst_mv)
        except Exception as e:
            print(f"  [WARN INDEX] {clip_id}: {e}", flush=True)

    mp4_ok = False
    try:
        fps = 2.0 if is_sync10 else 12.0
        build_episode_video(dst_ep, mp4_path, fps=fps)
        mp4_ok = True
    except Exception as e:
        print(f"  [WARN MP4] {clip_id}: {e}", flush=True)

    if not keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)

    return {
        "clip_id": clip_id,
        "skipped": False,
        "kind": "sync10" if is_sync10 else "burst",
        "num_frames": summary.get("num_frames", 0),
        "reproj_px": summary.get("median_reproj_err_px"),
        "qa_pass": qa.get("qa_pass"),
        "actors": qa.get("max_primary_actors"),
        "mp4_ok": mp4_ok,
        "mp4_path": str(mp4_path) if mp4_ok else None,
        "decode_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Decode Leonida-4D Route C Live Gameplay Shadow Captures")
    ap.add_argument("--raw-root", type=Path, default=SHADOW_RAW)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw binary G-buffer dumps after decoding")
    ap.add_argument("--force", action="store_true", help="Re-decode clips even if already present in episodes/")
    ap.add_argument("--no-index-sync10", action="store_true")
    ap.add_argument("--no-showcase-refresh", action="store_true")
    args = ap.parse_args()

    for d in (args.raw_root, HDD_EPISODES, HDD_DATASET, HDD_VIDEOS):
        d.mkdir(parents=True, exist_ok=True)

    clip_dirs = sorted(p for p in args.raw_root.iterdir() if p.is_dir() and p.name.startswith("shadow_"))
    if not clip_dirs:
        print(f"[ShadowDecode] No shadow_* clips found in {args.raw_root}. Launch Play-GTA6-LiveShadowCapture.cmd and press F6/F7/F8 first!", flush=True)
        return 0

    print(f"[ShadowDecode] Found {len(clip_dirs)} shadow clip(s) in {args.raw_root}...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(decode_one_shadow_clip, d, args.keep_raw, args.force, not args.no_index_sync10)
            for d in clip_dirs
        ]
        for f in concurrent.futures.as_completed(futs):
            r = f.result()
            results.append(r)
            if r.get("skipped"):
                print(f"  [SKIP] {r['clip_id']} ({r.get('reason', 'already decoded')})", flush=True)
            else:
                print(
                    f"  [DECODED] {r['clip_id']} ({r['kind']}): {r['num_frames']}f in {r['decode_sec']}s | "
                    f"actors={r['actors']} | reproj={r['reproj_px']}px | mp4={r['mp4_ok']}",
                    flush=True,
                )

    decoded_cnt = sum(1 for r in results if not r.get("skipped"))
    if decoded_cnt > 0 and not args.no_showcase_refresh:
        print("[ShadowDecode] Refreshing Desktop Showcase...", flush=True)
        subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)

    print(f"[ShadowDecode] Complete: {decoded_cnt} newly decoded / {len(results)} total.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
