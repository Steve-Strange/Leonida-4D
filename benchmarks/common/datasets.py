#!/usr/bin/env python3
"""Unified dataset loaders for CORE4D Real Mini-Benchmark and GTA6-MV-Bench."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resolve_path(base: Path, val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    p = Path(val)
    if p.is_absolute():
        return str(p)
    return str(base / p)


def load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_human_mask(path: str, human_ids: Optional[Sequence[int]] = None) -> np.ndarray:
    """Load binary human mask (uint8 in {0, 1}) from PNG/NPY/NPZ."""
    p = str(path)
    if p.endswith(".npy"):
        arr = np.load(p)
    elif p.endswith(".npz"):
        z = np.load(p)
        arr = z[z.files[0]]
    else:
        arr = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"Failed to read mask: {path}")
        if arr.ndim == 3:
            arr = arr[..., 0] if np.array_equal(arr[..., 0], arr[..., 1]) else arr.max(axis=-1)
    if human_ids is not None and len(human_ids) > 0:
        mask = np.isin(arr, list(human_ids))
    else:
        mask = arr > 0
    return mask.astype(np.uint8)


def load_depth_meters(path: str, depth_scale: float = 1000.0, max_depth: float = 100.0) -> np.ndarray:
    """Load metric depth map (float32 meters) from NPY/NPZ/EXR/PNG16."""
    p = str(path)
    if p.endswith(".npy"):
        d = np.load(p).astype(np.float32)
    elif p.endswith(".npz"):
        z = np.load(p)
        key = "depth" if "depth" in z.files else z.files[0]
        d = z[key].astype(np.float32)
    else:
        raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Failed to read depth: {path}")
        if raw.ndim == 3:
            raw = raw[..., 0]
        if raw.dtype == np.uint16:
            d = raw.astype(np.float32) / float(depth_scale)
        else:
            d = raw.astype(np.float32)
    d = np.where(np.isfinite(d) & (d > 0.0) & (d <= max_depth), d, 0.0)
    return d.astype(np.float32)


def load_normals(path: str) -> np.ndarray:
    """Load camera/world surface normals (H, W, 3) float32 unit vectors."""
    p = str(path)
    if p.endswith(".npy"):
        n = np.load(p).astype(np.float32)
    elif p.endswith(".npz"):
        z = np.load(p)
        key = "normal" if "normal" in z.files else ("normals" if "normals" in z.files else z.files[0])
        n = z[key].astype(np.float32)
    else:
        raw = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Failed to read normal: {path}")
        if raw.ndim == 3 and raw.shape[2] >= 3:
            raw = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB)
        if raw.dtype == np.uint8:
            n = raw.astype(np.float32) / 127.5 - 1.0
        elif raw.dtype == np.uint16:
            n = raw.astype(np.float32) / 32767.5 - 1.0
        else:
            n = raw.astype(np.float32)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = norm[..., 0] > 0.2
    n = np.where(valid[..., None], n / np.clip(norm, 1e-6, None), 0.0)
    return n.astype(np.float32)


def apply_photometric_aug(rgb: np.ndarray, rng: random.Random) -> np.ndarray:
    """Domain-randomization photometric augmentation for Sim2Real robustness."""
    out = rgb.astype(np.float32)
    if rng.random() < 0.8:
        alpha = rng.uniform(0.75, 1.25)
        beta = rng.uniform(-22.0, 22.0)
        out = out * alpha + beta
    if rng.random() < 0.6:
        gains = np.array([rng.uniform(0.88, 1.12) for _ in range(3)], dtype=np.float32)
        out = out * gains[None, None, :]
    if rng.random() < 0.4:
        gamma = rng.uniform(0.8, 1.25)
        out = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma) * 255.0
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.25:
        noise = np.random.normal(0.0, rng.uniform(2.0, 8.0), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return out


def normalize_rgb_tensor(rgb: np.ndarray) -> torch.Tensor:
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()


class CORE4DRealSegDataset(Dataset):
    """CORE4D Real Mini-Benchmark Dataset (100 train from 5 early dates, 120 test from 5 disjoint late dates)."""

    def __init__(
        self,
        metadata_path: str | Path,
        split: str = "test",
        subset: Optional[str] = None,
        img_size: Tuple[int, int] = (448, 800),
        augment: bool = False,
        seed: int = 42,
    ):
        meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        rows = list(meta[split])
        if subset and split == "train":
            allowed = set(meta["train_subsets"][subset])
            rows = [r for r in rows if r["id"] in allowed]
        self.rows = rows
        self.img_size = img_size
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        rgb = load_rgb(r["rgb_path"])
        mask = load_human_mask(r["mask_human_path"])
        th, tw = self.img_size

        if self.augment:
            if self.rng.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if self.rng.random() < 0.7:
                scale = self.rng.uniform(0.75, 1.25)
                nh, nw = max(64, int(th * scale)), max(64, int(tw * scale))
                rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                if nh >= th and nw >= tw:
                    y0 = self.rng.randint(0, nh - th)
                    x0 = self.rng.randint(0, nw - tw)
                    rgb = rgb[y0:y0 + th, x0:x0 + tw]
                    mask = mask[y0:y0 + th, x0:x0 + tw]
                else:
                    pad_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
                    pad_m = np.zeros((th, tw), dtype=np.uint8)
                    cy, cx = min(nh, th), min(nw, tw)
                    y0 = self.rng.randint(0, max(0, th - cy))
                    x0 = self.rng.randint(0, max(0, tw - cx))
                    sy0 = self.rng.randint(0, max(0, nh - cy))
                    sx0 = self.rng.randint(0, max(0, nw - cx))
                    pad_rgb[y0:y0 + cy, x0:x0 + cx] = rgb[sy0:sy0 + cy, sx0:sx0 + cx]
                    pad_m[y0:y0 + cy, x0:x0 + cx] = mask[sy0:sy0 + cy, sx0:sx0 + cx]
                    rgb, mask = pad_rgb, pad_m
            else:
                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            rgb = apply_photometric_aug(rgb, self.rng)
        else:
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)

        return {
            "id": r["id"],
            "image": normalize_rgb_tensor(rgb),
            "mask": torch.from_numpy(mask.copy()).float(),
            "domain": "core4d_real",
            "meta": {
                "date": r.get("date", "unknown"),
                "camera": r.get("camera", "unknown"),
                "object_category": r.get("object_category", "unknown"),
                "action_label": r.get("action_label", "unknown"),
                "view_type": "exo",
                "lighting": "indoor_real",
                "scene_id": r.get("date", "unknown"),
            },
        }


def _gta6_w2v_to_opencv_tcw(world_to_view: Sequence[float]) -> np.ndarray:
    """Verified exact conversion from GTA6 row-major OpenGL world_to_view -> OpenCV 4x4 T_cw (0.498px reproj)."""
    M = np.asarray(world_to_view, dtype=np.float64).reshape(4, 4)
    S_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    return S_cv @ M.T


def _infer_gta6_lighting(seq_name: str, lighting_tag: str) -> str:
    txt = f"{seq_name} {lighting_tag}".lower()
    if "night" in txt or "neon" in txt:
        return "night"
    if "sunset" in txt or "dusk" in txt or "golden" in txt:
        return "sunset"
    if "rain" in txt or "storm" in txt or "fog" in txt:
        return "rain"
    return "day"


def discover_gta6_records(
    gta6_root: str | Path,
    manifest_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Load GTA6-MV-Bench records from native sequence annotations/*.json, manifest JSON/JSONL, or directory crawl."""
    root = Path(gta6_root)

    # 1. Native GTA6-MV-Bench per-sequence annotations/*.json layout (verified exact schema!)
    if manifest_path is None and root.is_dir():
        ann_files = sorted(root.glob("*/annotations/*.json"))
        if ann_files:
            records: List[Dict[str, Any]] = []
            for af in ann_files:
                try:
                    j = json.loads(af.read_text(encoding="utf-8"))
                except Exception:
                    continue
                seq_dir = af.parent.parent
                seq_name = str(j.get("sequence") or seq_dir.name)
                frame_id = str(j.get("frame_id") or af.stem)
                files = j.get("files") or {}

                def _seq_file(key: str, fallback_sub: str, fallback_ext: str) -> Optional[str]:
                    rel = files.get(key)
                    if rel:
                        p = seq_dir / rel
                        if p.is_file():
                            return str(p)
                    p2 = seq_dir / fallback_sub / f"{frame_id}{fallback_ext}"
                    return str(p2) if p2.is_file() else None

                rgb = _seq_file("rgb", "rgb", ".png")
                if not rgb:
                    continue
                hmask = _seq_file("instance_mask_png", "instance_mask", ".png")
                hand_mask = _seq_file("hand_mask_png", "hand_mask", ".png")
                depth = _seq_file("depth_npy", "depth", ".npy")
                normal = _seq_file("normal_npy", "normal", ".npy")

                cam = j.get("camera") or {}
                K = cam.get("intrinsics_K")
                T_cw, T_wc = None, None
                if cam.get("world_to_view") is not None:
                    T_cw = _gta6_w2v_to_opencv_tcw(cam["world_to_view"])
                    T_wc = np.linalg.inv(T_cw)

                cam_type = str(cam.get("cam_type") or ("ego" if "ego" in frame_id.lower() else "exo")).lower()
                scene_tag = str(j.get("scene_tag") or "").strip() or seq_name
                lighting = _infer_gta6_lighting(seq_name, str(j.get("lighting_tag") or ""))

                # Extract deterministic sorted 3D bone coordinates & visibility across all actors
                actors_out = []
                for act in j.get("actors") or []:
                    bones = act.get("bones") or {}
                    if not isinstance(bones, dict) or not bones:
                        continue
                    bnames = sorted(bones.keys())
                    xyz = []
                    vis = []
                    for bn in bnames:
                        bv = bones[bn]
                        w = bv.get("world")
                        if w is not None and len(w) == 3:
                            xyz.append(w)
                            vis.append(bool(bv.get("visible", True) and bv.get("on_screen", True)))
                    if xyz:
                        actors_out.append({
                            "instance_id": act.get("instance_id"),
                            "role": act.get("role", ""),
                            "bone_names": bnames,
                            "joints_3d": xyz,
                            "visible": vis,
                            "hands_3d_derived": act.get("hands_3d_derived"),
                        })

                records.append({
                    "id": f"{seq_name}__{frame_id}",
                    "sequence": seq_name,
                    "frame_id": frame_id,
                    "rgb_path": rgb,
                    "human_mask_path": hmask,
                    "hand_mask_path": hand_mask,
                    "human_ids": None,  # instance_mask > 0 are all humans
                    "depth_path": depth,
                    "depth_scale": 1.0,  # .npy is already float32 meters
                    "normal_path": normal,
                    "split": "all",
                    "scene_id": seq_name,
                    "scene_tag": scene_tag,
                    "lighting": lighting,
                    "lighting_tag": str(j.get("lighting_tag") or ""),
                    "view_type": cam_type,
                    "camera": str(cam.get("cam_tag") or frame_id),
                    "timestamp": seq_name,  # All views in a static/synced GTA6 capture seq share the same scene pose!
                    "resolution": j.get("resolution"),
                    "K": K,
                    "T_cw": T_cw.tolist() if T_cw is not None else None,
                    "world_from_camera": T_wc.tolist() if T_wc is not None else None,
                    "actors": actors_out,
                    "skeletons_3d": [pt for a in actors_out for pt in a["joints_3d"]] if actors_out else None,
                    "skeletons_vis": [v for a in actors_out for v in a["visible"]] if actors_out else None,
                })
            if records:
                return records

    # 2. Explicit JSON/JSONL manifest fallback
    cands = []
    if manifest_path:
        cands.append(Path(manifest_path))
    for name in ("manifest.json", "index.json", "metadata.json", "frames.jsonl", "benchmark_manifest.json"):
        p = root / name
        if p.is_file():
            cands.append(p)

    records: List[Dict[str, Any]] = []
    if cands and cands[0].is_file():
        mp = cands[0]
        base = mp.parent
        if mp.suffix == ".jsonl":
            raw_rows = [json.loads(line) for line in mp.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            obj = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                raw_rows = obj
            elif isinstance(obj, dict):
                raw_rows = []
                for k in ("frames", "samples", "records", "items"):
                    if k in obj and isinstance(obj[k], list):
                        raw_rows = obj[k]
                        break
                if not raw_rows:
                    for sp in ("train", "val", "test"):
                        if sp in obj and isinstance(obj[sp], list):
                            for item in obj[sp]:
                                row = dict(item)
                                row.setdefault("split", sp)
                                raw_rows.append(row)
            else:
                raw_rows = []

        for idx, r in enumerate(raw_rows):
            rgb = _resolve_path(base, r.get("rgb_path") or r.get("rgb") or r.get("image_path") or r.get("color_path"))
            if not rgb or not os.path.isfile(rgb):
                continue
            hmask = _resolve_path(
                base,
                r.get("human_mask_path") or r.get("ped_mask_path") or r.get("person_mask_path")
                or r.get("mask_human_path") or r.get("mask_path") or r.get("seg_path") or r.get("semantic_path"),
            )
            depth = _resolve_path(base, r.get("depth_path") or r.get("metric_depth_path") or r.get("depth"))
            normal = _resolve_path(base, r.get("normal_path") or r.get("normals_path") or r.get("normal"))
            records.append({
                "id": str(r.get("id") or r.get("frame_id") or f"gta6_{idx:06d}"),
                "rgb_path": rgb,
                "human_mask_path": hmask,
                "human_ids": r.get("human_ids") or r.get("ped_class_ids"),
                "depth_path": depth,
                "depth_scale": float(r.get("depth_scale", 1000.0)),
                "normal_path": normal,
                "split": str(r.get("split", "all")).lower(),
                "scene_id": str(r.get("scene_id") or r.get("scene") or r.get("location") or "scene_0"),
                "lighting": str(r.get("lighting") or r.get("time_of_day") or r.get("weather") or "day").lower(),
                "view_type": str(r.get("view_type") or ("ego" if "ego" in str(r.get("camera_id", r.get("camera", ""))).lower() else "exo")).lower(),
                "camera": str(r.get("camera_id") or r.get("camera") or "cam0"),
                "timestamp": r.get("timestamp", r.get("frame_idx", idx)),
                "K": r.get("K") or r.get("intrinsics"),
                "world_from_camera": r.get("world_from_camera") or r.get("T_wc") or r.get("c2w"),
                "skeletons_3d": r.get("skeletons_3d") or r.get("joints_3d") or r.get("peds_3d"),
            })
        return records

    if not root.is_dir():
        return []
    for rgb_file in sorted(root.rglob("*.png")) + sorted(root.rglob("*.jpg")):
        parts_lower = [p.lower() for p in rgb_file.parts]
        if any(tok in parts_lower for tok in ("mask", "seg", "depth", "normal", "vis", "overlay")):
            continue
        if any(tok in rgb_file.stem.lower() for tok in ("_mask", "_seg", "_depth", "_normal", "_inst")):
            continue
        parent = rgb_file.parent
        scene_root = parent.parent if parent.name.lower() in ("rgb", "color", "images", "frames") else parent
        stem = rgb_file.stem

        def find_mod(dirs, suffixes):
            for dname in dirs:
                for ext in (".npy", ".npz", ".png", ".exr"):
                    cand = scene_root / dname / f"{stem}{ext}"
                    if cand.is_file():
                        return str(cand)
            for suf in suffixes:
                for ext in (".npy", ".npz", ".png", ".exr"):
                    cand = parent / f"{stem}{suf}{ext}"
                    if cand.is_file():
                        return str(cand)
            return None

        hmask = find_mod(("mask_human", "human_mask", "ped_mask", "mask", "masks", "seg", "semantic"), ("_human_mask", "_ped_mask", "_mask", "_seg"))
        depth = find_mod(("depth", "depths", "metric_depth"), ("_depth",))
        normal = find_mod(("normal", "normals"), ("_normal", "_normals"))
        rel = str(rgb_file.relative_to(root))
        rel_l = rel.lower()
        lighting = "night" if "night" in rel_l else ("sunset" if ("sunset" in rel_l or "dusk" in rel_l) else ("rain" if "rain" in rel_l else "day"))
        view_type = "ego" if ("ego" in rel_l or "pov" in rel_l or "fpv" in rel_l) else "exo"
        scene_id = rgb_file.relative_to(root).parts[0] if len(rgb_file.relative_to(root).parts) > 1 else "scene_0"
        records.append({
            "id": rel.replace("/", "_").replace("\\", "_").rsplit(".", 1)[0],
            "rgb_path": str(rgb_file),
            "human_mask_path": hmask,
            "human_ids": None,
            "depth_path": depth,
            "depth_scale": 1000.0,
            "normal_path": normal,
            "split": "all",
            "scene_id": scene_id,
            "lighting": lighting,
            "view_type": view_type,
            "camera": parent.name,
        })
    return records


class GTA6MVBenchDataset(Dataset):
    """Flexible multi-modal dataset loader for GTA6-MV-Bench (RGB + Human Mask + Metric Depth + Normals)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        img_size: Tuple[int, int] = (448, 800),
        require_mask: bool = False,
        require_depth: bool = False,
        require_normal: bool = False,
        augment: bool = False,
        max_depth: float = 80.0,
        seed: int = 42,
    ):
        filtered = []
        for r in records:
            if require_mask and (not r.get("human_mask_path") or not os.path.isfile(r["human_mask_path"])):
                continue
            if require_depth and (not r.get("depth_path") or not os.path.isfile(r["depth_path"])):
                continue
            if require_normal and (not r.get("normal_path") or not os.path.isfile(r["normal_path"])):
                continue
            filtered.append(r)
        self.rows = filtered
        self.img_size = img_size
        self.augment = augment
        self.max_depth = max_depth
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        rgb = load_rgb(r["rgb_path"])
        th, tw = self.img_size
        flip = self.augment and (self.rng.random() < 0.5)

        if flip:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
        if self.augment:
            rgb = apply_photometric_aug(rgb, self.rng)

        out: Dict[str, Any] = {
            "id": r["id"],
            "image": normalize_rgb_tensor(rgb),
            "domain": "gta6_synth",
            "meta": {
                "scene_id": r.get("scene_id", "unknown"),
                "lighting": r.get("lighting", "day"),
                "view_type": r.get("view_type", "exo"),
                "camera": r.get("camera", "cam0"),
                "date": r.get("scene_id", "unknown"),
            },
        }

        if r.get("human_mask_path") and os.path.isfile(r["human_mask_path"]):
            mask = load_human_mask(r["human_mask_path"], r.get("human_ids"))
            if flip:
                mask = np.ascontiguousarray(mask[:, ::-1])
            mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            out["mask"] = torch.from_numpy(mask.copy()).float()
            out["has_mask"] = True
        else:
            out["mask"] = torch.zeros((th, tw), dtype=torch.float32)
            out["has_mask"] = False

        if r.get("depth_path") and os.path.isfile(r["depth_path"]):
            depth = load_depth_meters(r["depth_path"], depth_scale=r.get("depth_scale", 1000.0), max_depth=self.max_depth)
            if flip:
                depth = np.ascontiguousarray(depth[:, ::-1])
            depth = cv2.resize(depth, (tw, th), interpolation=cv2.INTER_NEAREST)
            out["depth"] = torch.from_numpy(depth.copy()).float()
            out["has_depth"] = True
        else:
            out["depth"] = torch.zeros((th, tw), dtype=torch.float32)
            out["has_depth"] = False

        if r.get("normal_path") and os.path.isfile(r["normal_path"]):
            normal = load_normals(r["normal_path"])
            # GTA6 native normal.npy is stored in world space; transform to OpenCV camera space (R_cw @ n)
            # Verified: median 4.86 deg vs depth-derived camera normals (raw world normals had 98.64 deg!).
            if r.get("T_cw") is not None:
                R_cw = np.asarray(r["T_cw"], dtype=np.float32)[:3, :3]
                n_norm = np.linalg.norm(normal, axis=-1, keepdims=True)
                valid_n = n_norm[..., 0] > 0.2
                normal_cam = np.einsum("ij,hwj->hwi", R_cw, normal)
                cn_norm = np.linalg.norm(normal_cam, axis=-1, keepdims=True)
                normal = np.where(valid_n[..., None], normal_cam / np.clip(cn_norm, 1e-6, None), 0.0).astype(np.float32)
            if flip:
                normal = np.ascontiguousarray(normal[:, ::-1, :])
                normal[..., 0] = -normal[..., 0]
            normal = cv2.resize(normal, (tw, th), interpolation=cv2.INTER_LINEAR)
            norm = np.linalg.norm(normal, axis=-1, keepdims=True)
            normal = np.where(norm > 0.2, normal / np.clip(norm, 1e-6, None), 0.0)
            out["normal"] = torch.from_numpy(normal.transpose(2, 0, 1).copy()).float()
            out["has_normal"] = True
        else:
            out["normal"] = torch.zeros((3, th, tw), dtype=torch.float32)
            out["has_normal"] = False

        return out
