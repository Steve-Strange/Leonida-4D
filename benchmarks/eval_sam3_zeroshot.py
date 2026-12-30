#!/usr/bin/env python3
"""Zero-shot evaluation wrapper for a production prompt-free bilateral hand segmentation model based on SAM3 (FT-1219).

Loads the SAM3 bilateral hand inference bundle from:
  ./checkpoints/sam3_ft_bundle
with native SAM3 base checkpoint:
  ./checkpoints/sam3_native_base.pt

Supports:
  1. Single-frame prompt-free OD hand detection & segmentation (left/right hands + visibility).
  2. Batch evaluation over a directory of RGB images, CORE4D metadata.json, or GTA6 manifest.json.
  3. Optional ground-truth hand mask scoring (mIoU, Hand IoU, Dice, Boundary F1) when GT hand masks exist.
  4. High-res qualitative visualization overlays & production label PNGs (0=bg, 1=right, 2=left).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

DEFAULT_BUNDLE_DIR = Path("./checkpoints/sam3_ft_bundle")
DEFAULT_NATIVE_PT = Path("./checkpoints/sam3_native_base.pt")
DEFAULT_DEV_DEPS = Path("./third_party/sam3_deps")
SUITE_ROOT = Path(__file__).resolve().parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from common.datasets import discover_gta6_records
from common.metrics import SegMetricAccumulator


def setup_sam3_env(bundle_dir: Path, native_pt: Path, dev_deps: Path) -> None:
    os.environ["MI_NATIVE_BASE_PT"] = str(native_pt)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for p in (str(dev_deps), str(bundle_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def preprocess_bgr_for_sam3(img_bgr: np.ndarray, size: int = 1008):
    """Standard 1008x1008 bilinear resize and [-1, 1] normalization preprocessing for SAM3 inference."""
    import torch

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
    return tensor


def render_overlay(
    img_bgr: np.ndarray,
    masks_by_side: Dict[str, np.ndarray],
    vis_by_side: Dict[str, float],
    gt_union: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> np.ndarray:
    vis = img_bgr.copy()
    colors = {"left": (60, 220, 60), "right": (60, 100, 255)}  # BGR: left=green, right=red-orange
    for side in ("left", "right"):
        m = masks_by_side.get(side)
        if m is None or not m.any():
            continue
        c = np.array(colors[side], dtype=np.float32)
        vis[m] = (0.52 * vis[m].astype(np.float32) + 0.48 * c).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, colors[side], 2)
    if gt_union is not None and gt_union.any():
        g_cnts, _ = cv2.findContours(gt_union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, g_cnts, -1, (255, 255, 0), 2)  # Cyan GT contour
    txt = title or f"FT-1219 Zero-Shot | L:{vis_by_side.get('left', 0.0):.2f} R:{vis_by_side.get('right', 0.0):.2f}"
    cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 920), 46), (0, 0, 0), -1)
    cv2.putText(vis, txt, (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


class SAM3FT1219ZeroShot:
    """Zero-shot wrapper for a production prompt-free bilateral hand segmentation model based on SAM3."""

    def __init__(
        self,
        device: str = "cuda:0",
        precision: str = "bf16",
        bundle_dir: Path = DEFAULT_BUNDLE_DIR,
        native_pt: Path = DEFAULT_NATIVE_PT,
        dev_deps: Path = DEFAULT_DEV_DEPS,
    ):
        setup_sam3_env(bundle_dir, native_pt, dev_deps)
        import torch
        import v4_1212_runtime as rt

        self.rt = rt
        self.device = device
        self.precision = precision
        t0 = time.time()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model, self.loading_report = rt.load_bundle(device)
        self.load_seconds = time.time() - t0
        self.gpu_mem_mb = torch.cuda.memory_allocated(device) / 1e6 if "cuda" in device else 0.0

    def predict_frame(self, img_bgr: np.ndarray, vis_thresh: float = 0.0, mask_thresh: float = 0.0) -> Dict:
        import torch
        import torch.nn.functional as F

        h, w = img_bgr.shape[:2]
        x = preprocess_bgr_for_sam3(img_bgr).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            enc = self.rt.encode(self.model.frontend, x, self.precision)
            features, sizes = enc["features"], enc["sizes"]
            main = features[-1].float() + self.model.frontend.tracker.no_mem_embed
            grids = [
                feat.float().permute(1, 2, 0).reshape(1, feat.shape[2], *sz)
                for feat, sz in zip([*features[:-1], main], sizes)
            ]
            out = self.model._decode_views(grids[-1], grids[:-1], 0, prompts=None)
            hi = out["high_res_masks"][0, :, 0]
            vis_logits = out["visibility_logits"][0]
            side_order = tuple(out["side_order"])

            hi_native = F.interpolate(hi.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)[0]
            vis_probs = torch.sigmoid(vis_logits).cpu().numpy()
            vis_logits_np = vis_logits.cpu().numpy()
            masks_np = hi_native.cpu().numpy()

        masks_by_side: Dict[str, np.ndarray] = {}
        vis_prob_by_side: Dict[str, float] = {}
        vis_logit_by_side: Dict[str, float] = {}
        area_ratio_by_side: Dict[str, float] = {}
        for idx, side in enumerate(side_order):
            vl = float(vis_logits_np[idx])
            vp = float(vis_probs[idx])
            vis_logit_by_side[side] = vl
            vis_prob_by_side[side] = vp
            m = (masks_np[idx] > mask_thresh) if (vl > vis_thresh) else np.zeros((h, w), dtype=bool)
            masks_by_side[side] = m
            area_ratio_by_side[side] = float(m.mean())

        union_mask = np.zeros((h, w), dtype=bool)
        for m in masks_by_side.values():
            union_mask |= m

        return {
            "side_order": side_order,
            "masks_by_side": masks_by_side,
            "union_mask": union_mask,
            "vis_prob_by_side": vis_prob_by_side,
            "vis_logit_by_side": vis_logit_by_side,
            "area_ratio_by_side": area_ratio_by_side,
            "union_area_ratio": float(union_mask.mean()),
        }


def collect_inputs(args) -> List[Dict]:
    items: List[Dict] = []
    if args.gta6_root:
        recs = discover_gta6_records(args.gta6_root)
        for r in recs:
            items.append({
                "id": r["id"],
                "rgb_path": r["rgb_path"],
                "hand_mask_path": r.get("hand_mask_path"),
                "actors": r.get("actors") or [],
                "meta": {k: r.get(k) for k in ("scene_id", "scene_tag", "lighting", "view_type", "camera") if r.get(k) is not None},
            })
    elif args.input_dir:
        d = Path(args.input_dir)
        imgs = sorted(list(d.glob("*.png")) + list(d.glob("*.jpg")) + list(d.glob("*.jpeg")))
        for p in imgs:
            items.append({"id": p.stem, "rgb_path": str(p), "meta": {"source": d.name}})
    elif args.manifest:
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        rows = data.get(args.split, data) if isinstance(data, dict) else data
        for r in rows:
            rgb = r.get("rgb_path") or r.get("rgb") or r.get("image")
            if rgb:
                items.append({
                    "id": str(r.get("id", Path(rgb).stem)),
                    "rgb_path": str(rgb),
                    "hand_mask_path": r.get("hand_mask_path") or r.get("mask_hand_path"),
                    "meta": {k: v for k, v in r.items() if k in ("date", "camera", "scene", "scene_id", "lighting", "view_type")},
                })
    if args.max_frames and args.max_frames > 0:
        items = items[: args.max_frames]
    return items


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot evaluator for a production prompt-free bilateral hand segmentation model based on SAM3"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--native-pt", type=Path, default=DEFAULT_NATIVE_PT)
    parser.add_argument("--dev-deps", type=Path, default=DEFAULT_DEV_DEPS)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--gta6-root", type=str, default=None, help="GTA6-MV-Bench root dir (auto-discovers rgb + hand_mask)")
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--vis-thresh", type=float, default=0.0)
    parser.add_argument("--save-vis-dir", type=str, default=None)
    parser.add_argument("--save-mask-dir", type=str, default=None)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    runner = SAM3FT1219ZeroShot(
        device="cuda:0",
        precision=args.precision,
        bundle_dir=args.bundle_dir,
        native_pt=args.native_pt,
        dev_deps=args.dev_deps,
    )
    print(
        f"[SAM3 FT-1219] Loaded {runner.loading_report['model_id']} in {runner.load_seconds:.2f}s | "
        f"strict={runner.loading_report['base']['strict']} ({runner.loading_report['base']['native_keys_loaded']} keys) | "
        f"GPU mem={runner.gpu_mem_mb:.1f} MB",
        flush=True,
    )

    report = {
        "model_id": runner.loading_report["model_id"],
        "bundle_dir": str(args.bundle_dir),
        "native_pt": str(args.native_pt),
        "load_seconds": round(runner.load_seconds, 3),
        "gpu_mem_allocated_mb": round(runner.gpu_mem_mb, 2),
        "base_load_report": runner.loading_report["base"],
        "stages_summary": {
            k: {"steps": v.get("steps"), "tensors": v.get("tensors"), "exact_readback": v.get("exact_readback")}
            for k, v in runner.loading_report["stages"].items()
        },
    }

    if args.verify_only:
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        t0 = time.time()
        res = runner.predict_frame(dummy, vis_thresh=args.vis_thresh)
        dt = time.time() - t0
        report["verify_dummy_forward"] = {
            "ok": True,
            "latency_ms": round(dt * 1000.0, 2),
            "side_order": list(res["side_order"]),
            "vis_prob_by_side": {k: round(v, 4) for k, v in res["vis_prob_by_side"].items()},
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["verify_dummy_forward"], indent=2))
        return

    items = collect_inputs(args)
    assert items, "No input frames found. Provide --input-dir or --manifest."
    vis_dir = Path(args.save_vis_dir) if args.save_vis_dir else None
    mask_dir = Path(args.save_mask_dir) if args.save_mask_dir else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)
    if mask_dir:
        mask_dir.mkdir(parents=True, exist_ok=True)

    acc = SegMetricAccumulator()
    acc_best_actor = SegMetricAccumulator()
    acc_side_left = SegMetricAccumulator()
    acc_side_right = SegMetricAccumulator()
    scored_gt = 0
    absent_gt_frames = 0
    absent_fp_frames = 0
    per_frame: List[Dict] = []
    t_start = time.time()
    for i, item in enumerate(items):
        img = cv2.imread(item["rgb_path"])
        if img is None:
            continue
        t0 = time.time()
        res = runner.predict_frame(img, vis_thresh=args.vis_thresh)
        ms = (time.time() - t0) * 1000.0

        row = {
            "id": item["id"],
            "latency_ms": round(ms, 2),
            "vis_prob_left": round(res["vis_prob_by_side"].get("left", 0.0), 4),
            "vis_prob_right": round(res["vis_prob_by_side"].get("right", 0.0), 4),
            "area_ratio_left": round(res["area_ratio_by_side"].get("left", 0.0), 5),
            "area_ratio_right": round(res["area_ratio_by_side"].get("right", 0.0), 5),
            "detected_any_hand": bool(res["union_mask"].any()),
            "detected_both_hands": bool(
                res["masks_by_side"].get("left", np.zeros(1)).any()
                and res["masks_by_side"].get("right", np.zeros(1)).any()
            ),
            "meta": item.get("meta", {}),
        }

        gt_union_for_vis = None
        if item.get("hand_mask_path") and Path(item["hand_mask_path"]).is_file():
            gt = cv2.imread(item["hand_mask_path"], cv2.IMREAD_UNCHANGED)
            if gt is not None:
                if gt.ndim == 3:
                    gt = gt[..., 0]
                if gt.shape[:2] != res["union_mask"].shape:
                    gt = cv2.resize(gt, (res["union_mask"].shape[1], res["union_mask"].shape[0]), interpolation=cv2.INTER_NEAREST)
                gt_union = gt > 0
                gt_union_for_vis = gt_union
                if not gt_union.any():
                    absent_gt_frames += 1
                    if res["union_mask"].any():
                        absent_fp_frames += 1
                    row["gt_absent"] = True
                else:
                    m = acc.update(res["union_mask"], gt_union, meta=item.get("meta", {}))
                    row["hand_iou_all"] = round(m["person_iou"], 5)
                    row["hand_dice_all"] = round(m["dice_f1"], 5)
                    row["hand_bf1_all"] = round(m["boundary_f1"], 5)
                    scored_gt += 1

                    # Best-matching single-actor GT hand pair (fair eval for 2-slot single-person FT-1219 on multi-person scenes!)
                    best_gt_actor = gt_union
                    best_actor_l, best_actor_r = None, None
                    best_iou_val = -1.0
                    for act in item.get("actors") or []:
                        h3d = act.get("hands_3d_derived") or {}
                        lid = (h3d.get("left") or {}).get("label_id")
                        rid = (h3d.get("right") or {}).get("label_id")
                        al = (gt == int(lid)) if lid is not None else np.zeros_like(gt_union)
                        ar = (gt == int(rid)) if rid is not None else np.zeros_like(gt_union)
                        au = al | ar
                        if not au.any():
                            continue
                        inter = float((res["union_mask"] & au).sum())
                        union = float((res["union_mask"] | au).sum())
                        iou_a = inter / max(union, 1.0)
                        if iou_a > best_iou_val:
                            best_iou_val = iou_a
                            best_gt_actor = au
                            best_actor_l, best_actor_r = al, ar
                    mb = acc_best_actor.update(res["union_mask"], best_gt_actor, meta=item.get("meta", {}))
                    row["hand_iou_best_actor"] = round(mb["person_iou"], 5)
                    row["hand_dice_best_actor"] = round(mb["dice_f1"], 5)
                    row["hand_bf1_best_actor"] = round(mb["boundary_f1"], 5)
                    if best_actor_l is not None and best_actor_l.any():
                        ml = acc_side_left.update(res["masks_by_side"].get("left", np.zeros_like(gt_union)), best_actor_l, meta=item.get("meta", {}))
                        row["left_iou"] = round(ml["person_iou"], 5)
                    if best_actor_r is not None and best_actor_r.any():
                        mr = acc_side_right.update(res["masks_by_side"].get("right", np.zeros_like(gt_union)), best_actor_r, meta=item.get("meta", {}))
                        row["right_iou"] = round(mr["person_iou"], 5)
        elif item.get("meta"):
            # Frames without hand_mask file in GTA6 are absent-hand frames (e.g., back views / out-of-frame hands)
            absent_gt_frames += 1
            if res["union_mask"].any():
                absent_fp_frames += 1
            row["gt_absent"] = True

        if vis_dir:
            iou_str = f" | AllIoU={row.get('hand_iou_all', -1):.2f} ActIoU={row.get('hand_iou_best_actor', -1):.2f}" if "hand_iou_all" in row else " | GT:absent"
            title = f"{item['id']} | L:{row['vis_prob_left']:.2f} R:{row['vis_prob_right']:.2f}{iou_str}"
            ov = render_overlay(img, res["masks_by_side"], res["vis_prob_by_side"], gt_union=gt_union_for_vis, title=title)
            cv2.imwrite(str(vis_dir / f"{item['id']}_ft1219.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if mask_dir:
            lbl = np.zeros(res["union_mask"].shape, dtype=np.uint8)
            if "right" in res["masks_by_side"]:
                lbl[res["masks_by_side"]["right"]] = 1
            if "left" in res["masks_by_side"]:
                lbl[res["masks_by_side"]["left"]] = 2
            cv2.imwrite(str(mask_dir / f"{item['id']}_hand_lbl.png"), lbl)

        per_frame.append(row)
        if (i + 1) % 20 == 0 or (i + 1) == len(items):
            print(f"  [{i+1}/{len(items)}] {item['id']} | {ms:.1f}ms | L={row['vis_prob_left']:.2f} R={row['vis_prob_right']:.2f} | AllIoU={row.get('hand_iou_all', -1):.3f}", flush=True)

    elapsed = time.time() - t_start
    report["eval"] = {
        "num_frames": len(per_frame),
        "total_seconds": round(elapsed, 2),
        "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in per_frame])), 2) if per_frame else 0.0,
        "fps": round(len(per_frame) / max(elapsed, 1e-6), 2),
        "any_hand_detection_rate": round(float(np.mean([r["detected_any_hand"] for r in per_frame])), 4) if per_frame else 0.0,
        "both_hands_detection_rate": round(float(np.mean([r["detected_both_hands"] for r in per_frame])), 4) if per_frame else 0.0,
        "mean_vis_prob_left": round(float(np.mean([r["vis_prob_left"] for r in per_frame])), 4) if per_frame else 0.0,
        "mean_vis_prob_right": round(float(np.mean([r["vis_prob_right"] for r in per_frame])), 4) if per_frame else 0.0,
        "scored_gt_frames": scored_gt,
        "absent_gt_frames": absent_gt_frames,
        "absent_fp_frames": absent_fp_frames,
        "absent_fp_rate": round(absent_fp_frames / max(absent_gt_frames, 1), 4) if absent_gt_frames else None,
        "gt_metrics_all_hands": acc.summary(("scene_id", "lighting", "view_type", "camera", "date")) if scored_gt > 0 else None,
        "gt_metrics_best_actor": acc_best_actor.summary(("scene_id", "lighting", "view_type", "camera", "date")) if scored_gt > 0 else None,
        "gt_metrics_left_side": acc_side_left.summary(("scene_id", "lighting", "view_type")) if acc_side_left.per_image else None,
        "gt_metrics_right_side": acc_side_right.summary(("scene_id", "lighting", "view_type")) if acc_side_right.per_image else None,
        "per_frame": per_frame,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAM3 FT-1219] Saved report to {args.out_json} | FPS={report['eval']['fps']} | any_hand_rate={report['eval']['any_hand_detection_rate']}")


if __name__ == "__main__":
    main()
