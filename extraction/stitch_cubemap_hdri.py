#!/usr/bin/env python3
"""
Stitch 6-face GTA VI NGX linear HDR cubemap dumps (RGBA16F Output buffer + exact GPU WorldToView/ViewToClip)
into true 32-bit floating-point 360-degree equirectangular HDRIs (.hdr Radiance RGBE + .exr if supported + .png preview)
for direct ingestion into Blender 4.5 / SAPIEN 3.0.3 HandRender.
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import json
import math
import struct
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

from process_dataset import decode_buffer, aces_tonemap

RAW_HDRI_ROOT = Path(r".\capture_runtime\raw\hdris")
OUT_HDRI_ROOT = Path(r".\capture_runtime\dataset\hdris")


def write_radiance_hdr(path: Path, rgb_f32: np.ndarray):
    """Write standard Radiance RGBE (.hdr) file (supported natively by Blender, SAPIEN, OpenCV, imageio)."""
    h, w, _ = rgb_f32.shape
    img = np.clip(np.nan_to_num(rgb_f32[:, :, :3], nan=0.0, posinf=65000.0, neginf=0.0), 0.0, 65000.0).astype(np.float32)
    brightest = np.maximum(np.maximum(img[:, :, 0], img[:, :, 1]), img[:, :, 2])
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = brightest > 1e-32
    mant, exp = np.frexp(brightest[nz])
    scale = (mant * 256.0) / brightest[nz]
    rgbe[nz, 0] = np.clip(img[nz, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 1] = np.clip(img[nz, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 2] = np.clip(img[nz, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[nz, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {h} +X {w}\n".encode("ascii"))
        f.write(rgbe.tobytes())


def stitch_one_hdri(cube_dir: Path, out_dir: Path, eq_w: int = 2048, eq_h: int = 1024) -> dict:
    face_jsons = sorted(cube_dir.glob("face_*_gpu.json"))
    if len(face_jsons) < 6:
        raise RuntimeError(f"Expected 6 cubemap faces in {cube_dir}, found {len(face_jsons)}")

    faces = []
    # Normalize all 6 faces to a common radiance scale using pre_exposure so seams match seamlessly
    for fj in face_jsons:
        gpu = json.loads(fj.read_text(encoding="utf-8"))
        buf = gpu["buffers"]["output"]
        arr = decode_buffer(cube_dir / buf["file"], buf)[:, :, :3]
        pre_exp = float(gpu.get("pre_exposure", 1.0))
        if pre_exp > 1e-4 and abs(pre_exp - 1.0) > 1e-3:
            arr = arr / pre_exp
        arr = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=50.0, neginf=0.0), 0.0)
        w2v = np.array(gpu["world_to_view"], dtype=np.float64).reshape(4, 4)
        v2c = np.array(gpu["view_to_clip"], dtype=np.float64).reshape(4, 4)
        # Direction-only rotation part (row-vector convention: d_view = d_world @ R_w2v)
        R_w2v = w2v[:3, :3]
        faces.append({
            "name": fj.stem,
            "img": arr.astype(np.float32),
            "h": arr.shape[0],
            "w": arr.shape[1],
            "R_w2v": R_w2v,
            "p00": float(v2c[0, 0]),
            "p11": float(v2c[1, 1]),
        })

    # Build equirectangular world direction grid (Z-up RAGE world -> Blender Z-up world!)
    u = (np.arange(eq_w, dtype=np.float64) + 0.5) / eq_w  # [0, 1]
    v = (np.arange(eq_h, dtype=np.float64) + 0.5) / eq_h  # [0, 1] (top=+Z zenith, bottom=-Z nadir)
    lon = (u - 0.5) * 2.0 * math.pi  # [-pi, pi]
    lat = (0.5 - v) * math.pi        # [+pi/2, -pi/2]
    cos_lat = np.cos(lat)[:, None]
    dx = cos_lat * np.sin(lon)[None, :]
    dy = cos_lat * np.cos(lon)[None, :]
    dz = np.sin(lat)[:, None] * np.ones((1, eq_w), dtype=np.float64)
    dirs = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)  # (N, 3)

    accum = np.zeros((eq_h * eq_w, 3), dtype=np.float64)
    wsum = np.zeros((eq_h * eq_w, 1), dtype=np.float64)

    for fc in faces:
        # Transform world unit ray to camera view space: v = d @ R_w2v; camera looks down -Z
        vdir = dirs @ fc["R_w2v"]
        vz = vdir[:, 2]
        in_front = vz < -0.15
        if not np.any(in_front):
            continue
        idx = np.nonzero(in_front)[0]
        vx = vdir[idx, 0]
        vy = vdir[idx, 1]
        z_pos = -vz[idx]
        ndc_x = (vx * fc["p00"]) / z_pos
        ndc_y = (vy * fc["p11"]) / z_pos
        # Margin-weighted bilinear sample strictly inside [-0.99, 0.99]
        inside = (np.abs(ndc_x) <= 0.995) & (np.abs(ndc_y) <= 0.995)
        if not np.any(inside):
            continue
        idx = idx[inside]
        nx = ndc_x[inside]
        ny = ndc_y[inside]
        px = ((nx * 0.5 + 0.5) * (fc["w"] - 1)).astype(np.float32)
        py = ((0.5 - ny * 0.5) * (fc["h"] - 1)).astype(np.float32)

        # Vectorized NumPy bilinear interpolation (no 32767-row cv2.remap limit!)
        x0 = np.floor(px).astype(np.int32)
        y0 = np.floor(py).astype(np.int32)
        x1 = np.clip(x0 + 1, 0, fc["w"] - 1)
        y1 = np.clip(y0 + 1, 0, fc["h"] - 1)
        x0 = np.clip(x0, 0, fc["w"] - 1)
        y0 = np.clip(y0, 0, fc["h"] - 1)
        wx = (px - x0)[:, None]
        wy = (py - y0)[:, None]
        im = fc["img"]
        sampled = (
            im[y0, x0] * ((1.0 - wx) * (1.0 - wy))
            + im[y0, x1] * (wx * (1.0 - wy))
            + im[y1, x0] * ((1.0 - wx) * wy)
            + im[y1, x1] * (wx * wy)
        )

        # Smooth feather weight favoring center of each face (eliminates seam lines completely)
        margin = np.minimum(1.0 - np.abs(nx), 1.0 - np.abs(ny))
        weight = np.power(np.clip(margin, 1e-4, 1.0), 2.5)[:, None]
        accum[idx] += sampled.astype(np.float64) * weight
        wsum[idx] += weight

    valid = (wsum > 1e-5).reshape(eq_h, eq_w)
    eq_hdr = (accum / np.maximum(wsum, 1e-6)).reshape(eq_h, eq_w, 3).astype(np.float32)
    # Fill any tiny <=2% pole/seam corner gaps cleanly via circular-wrapped distance-transform nearest fill + smooth blur
    if not np.all(valid):
        hole_mask = (~valid)
        # Pure float32 normalized-convolution fill (zero uint8 quantization blowup at +6 EV night scenes!)
        pad = 64
        cur = np.concatenate([eq_hdr[:, -pad:], eq_hdr, eq_hdr[:, :pad]], axis=1).astype(np.float32)
        wmap = np.concatenate([valid[:, -pad:], valid, valid[:, :pad]], axis=1).astype(np.float32)
        m_pad = np.concatenate([hole_mask[:, -pad:], hole_mask, hole_mask[:, :pad]], axis=1)
        # Clamp contribution of ultra-bright lamps (> p98) only for hole interpolation
        p98 = float(np.percentile(eq_hdr[valid], 98))
        seed = np.minimum(cur, max(p98, 1e-4)) * wmap[:, :, None]
        for ksize in (31, 61, 101, 151, 151):
            num = cv2.GaussianBlur(seed, (ksize, ksize), 0)
            den = cv2.GaussianBlur(wmap, (ksize, ksize), 0)
            ok = den > 1e-6
            fill = np.where(ok[:, :, None], num / np.maximum(den[:, :, None], 1e-6), 0.0)
            update = m_pad & ok
            cur[update] = fill[update]
            seed[update] = fill[update]
            wmap[update] = 1.0
        eq_hdr[hole_mask] = cur[:, pad:-pad][hole_mask]
        cov_after = 1.0
    else:
        cov_after = 1.0

    out_dir.mkdir(parents=True, exist_ok=True)
    name = cube_dir.name
    hdr_path = out_dir / f"{name}.hdr"
    write_radiance_hdr(hdr_path, eq_hdr)

    exr_path = out_dir / f"{name}.exr"
    exr_ok = False
    try:
        # OpenCV expects BGR float32 for EXR
        exr_ok = bool(cv2.imwrite(str(exr_path), eq_hdr[:, :, ::-1].astype(np.float32)))
    except Exception:
        exr_ok = False

    preview = aces_tonemap(eq_hdr, 1.0)
    prev_path = out_dir / f"{name}_preview.png"
    Image.fromarray(preview).save(prev_path)

    cov = float(np.mean(wsum > 1e-5))
    info = {
        "name": name,
        "resolution": [eq_w, eq_h],
        "coverage": round(cov, 5),
        "hdr_path": str(hdr_path),
        "exr_path": str(exr_path) if exr_ok else None,
        "preview_path": str(prev_path),
        "radiance_p50": round(float(np.percentile(eq_hdr, 50)), 4),
        "radiance_p99": round(float(np.percentile(eq_hdr, 99)), 4),
        "radiance_max": round(float(np.max(eq_hdr)), 4),
    }
    print(f"[HDRI OK] {name}: {eq_w}x{eq_h} cov={cov*100:.2f}% exr={exr_ok} max_rad={info['radiance_max']:.2f}")
    return info


def main():
    if not RAW_HDRI_ROOT.exists():
        print(f"No raw HDRI folder at {RAW_HDRI_ROOT}")
        return 0
    results = []
    for d in sorted(p for p in RAW_HDRI_ROOT.iterdir() if p.is_dir()):
        try:
            results.append(stitch_one_hdri(d, OUT_HDRI_ROOT))
        except Exception as e:
            print(f"[HDRI WARN] {d.name}: {e}")
    OUT_HDRI_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_HDRI_ROOT / "hdris_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
