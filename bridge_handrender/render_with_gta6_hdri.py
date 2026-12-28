"""Render multi-view SMPL-X / MANO hand scenes comparing Poly Haven baseline HDRIs vs GTA VI 360 EXR HDRIs.

Usage (via HandRender Blender/SAPIEN Python env):
  # Production (after GTA VI EXRs arrive in ./data/leonida4d/hdris/):
  CUDA_VISIBLE_DEVICES=7 /var/tmp/handrender/env/bin/python render_with_gta6_hdri.py \
      --hdri-dir ./data/leonida4d/hdris \
      --out-dir ./data/leonida4d/handrender_bridge_out/hdri_comparison

  # Dry-run baseline + synthetic EXR verification (before GTA VI EXRs finish uploading):
  CUDA_VISIBLE_DEVICES=7 /var/tmp/handrender/env/bin/python render_with_gta6_hdri.py \
      --synthetic-exr-dryrun \
      --out-dir ./data/leonida4d/handrender_bridge_out/dryrun_hdri
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw

from common_sapien import (
    CALIBRATED_RIGS_JSON,
    DEFAULT_SMOKE_BODY,
    SEMANTIC_PALETTE,
    StandaloneSapienRenderer,
    draw_label_bar,
    load_fonts,
    localize_schedule_assets,
    make_hdri_thumbnail,
    make_orbit_camera,
    render_mask_overlay,
    tonemap_agx_batch,
)


def make_synthetic_test_exrs(dest_dir: Path) -> list[tuple[str, Path]]:
    """Generate two physically structured float32 .exr HDRIs (Sunset + Night Neon) to verify EXR ingestion."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    H, W = 256, 512
    v = np.linspace(0.0, np.pi, H, dtype=np.float32)[:, None]       # 0=zenith(+Z), pi=nadir(-Z)
    u = np.linspace(-np.pi, np.pi, W, dtype=np.float32)[None, :]    # azimuth
    dx = np.sin(v) * np.cos(u)
    dy = np.sin(v) * np.sin(u)
    dz = np.cos(v)

    created: list[tuple[str, Path]] = []

    # 1. Golden Sunset EXR (warm low sun + blue zenith sky + dark ground)
    sun_dir = np.array([0.65, 0.72, 0.24], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)
    cos_sun = np.clip(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], -1.0, 1.0)
    sky_t = np.clip(dz, 0.0, 1.0)
    horizon = np.exp(-np.abs(dz) * 5.0)
    rgb_sunset = np.zeros((H, W, 3), dtype=np.float32)
    rgb_sunset[..., 0] = 0.14 * (1.0 - sky_t) + 0.08 * sky_t + 1.8 * horizon
    rgb_sunset[..., 1] = 0.12 * (1.0 - sky_t) + 0.16 * sky_t + 0.75 * horizon
    rgb_sunset[..., 2] = 0.10 * (1.0 - sky_t) + 0.45 * sky_t + 0.25 * horizon
    # Ground bounce
    gmask = dz[:, 0] < 0
    rgb_sunset[gmask, :, :] = np.array([0.10, 0.07, 0.05], dtype=np.float32)
    # Bright sun disc + halo (high dynamic range > 60.0)
    sun_halo = 6.0 * np.power(np.clip(cos_sun, 0.0, 1.0), 24.0) + 65.0 * np.power(np.clip(cos_sun, 0.0, 1.0), 400.0)
    rgb_sunset[..., 0] += sun_halo * 1.0
    rgb_sunset[..., 1] += sun_halo * 0.58
    rgb_sunset[..., 2] += sun_halo * 0.22
    p_sunset = dest_dir / "synthetic_sunset_test.exr"
    cv2.imwrite(str(p_sunset), rgb_sunset[..., ::-1].astype(np.float32))
    created.append(("DryRun EXR: Sunset", p_sunset))

    # 2. Vice Neon Night EXR (deep indigo night sky + magenta & cyan streetlamp lobes)
    rgb_night = np.zeros((H, W, 3), dtype=np.float32)
    rgb_night[..., 0] = 0.015 + 0.025 * horizon
    rgb_night[..., 1] = 0.020 + 0.030 * horizon
    rgb_night[..., 2] = 0.045 + 0.055 * horizon
    l1 = np.array([-0.70, 0.55, 0.45], dtype=np.float32); l1 /= np.linalg.norm(l1)
    l2 = np.array([ 0.72, 0.45, 0.52], dtype=np.float32); l2 /= np.linalg.norm(l2)
    c1 = np.power(np.clip(dx * l1[0] + dy * l1[1] + dz * l1[2], 0.0, 1.0), 36.0)
    c2 = np.power(np.clip(dx * l2[0] + dy * l2[1] + dz * l2[2], 0.0, 1.0), 36.0)
    rgb_night[..., 0] += 18.0 * c1 + 1.5 * c2
    rgb_night[..., 1] += 2.2 * c1 + 14.0 * c2
    rgb_night[..., 2] += 16.0 * c1 + 19.0 * c2
    p_night = dest_dir / "synthetic_neon_night_test.exr"
    cv2.imwrite(str(p_night), rgb_night[..., ::-1].astype(np.float32))
    created.append(("DryRun EXR: Neon Night", p_night))

    return created


def build_cameras_for_pose(
    rig_name: str,
    n_views: int,
    aim: np.ndarray,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Select representative calibrated orbit views from E01-04 or Cube 1.5."""
    rig_data = json.loads(CALIBRATED_RIGS_JSON.read_text()) if CALIBRATED_RIGS_JSON.is_file() else None
    specs: list[dict[str, Any]] = []
    if rig_data and rig_name in ("e01_04", "cube15"):
        top8 = rig_data[rig_name]["top8_representative"]
        # Reorder so first 4 views give Front, Left-Side, Front-Right/High, Overhead/Rear
        order = [0, 2, 1, 6, 3, 4, 5, 7] if rig_name == "e01_04" else [1, 4, 3, 7, 0, 5, 6, 2]
        picked = [top8[i] for i in order[: min(n_views, len(top8))]]
        for idx, c in enumerate(picked):
            # Use comfortable tabletop orbit distance (0.95..1.45m) so hands & face fill the frame crisply
            raw_r = float(c.get("handrender_tabletop_radius_m", c["radius_m"]))
            r_use = float(np.clip(raw_r * 0.72, 0.88, 1.38))
            hfov = float(np.clip(c["hfov_deg"], 42.0, 52.0))
            roll = 0.0 if abs(float(c["roll_deg"])) > 90 else float(c["roll_deg"]) * 0.5
            specs.append(
                make_orbit_camera(
                    aim=aim,
                    azimuth_deg=float(c["azimuth_deg"]),
                    elev_deg=float(np.clip(c["elev_deg"], 8.0, 74.0)),
                    radius_m=r_use,
                    hfov_deg=hfov,
                    width=width,
                    height=height,
                    roll_deg=roll,
                    name=f"cam{idx}_{c['role']}",
                )
            )
        return specs

    # Fallback clean 4-view showcase rig
    defaults = [
        ("cam0_front",      -14.0, 24.0, 1.08, 46.0, 0.0),
        ("cam1_left_side",  -82.0, 26.0, 1.15, 46.0, 0.0),
        ("cam2_front_right", 36.0, 32.0, 1.12, 46.0, 0.0),
        ("cam3_overhead",   -22.0, 68.0, 1.00, 48.0, 0.0),
    ]
    for name, az, el, dist, fov, roll in defaults[:n_views]:
        specs.append(make_orbit_camera(aim, az, el, dist, fov, width, height, roll_deg=roll, name=name))
    return specs


def compute_auto_ev(hdr_rgb: np.ndarray, sem_mask: np.ndarray, target_mid: float = 0.26) -> float:
    """Estimate EV shift so foreground hands+head reach balanced mid-gray under AgX."""
    fg = (sem_mask == 1) | (sem_mask == 2) | (sem_mask == 5) | (sem_mask == 3) | (sem_mask == 4)
    if fg.sum() < 200:
        fg = sem_mask > 0
    luma = 0.2126 * hdr_rgb[..., 0] + 0.7152 * hdr_rgb[..., 1] + 0.0722 * hdr_rgb[..., 2]
    vals = luma[fg] if fg.any() else luma.ravel()
    vals = vals[np.isfinite(vals) & (vals > 1e-5)]
    if vals.size == 0:
        return 0.0
    med = float(np.percentile(vals, 60))
    ev = math.log2(target_mid / max(med, 1e-5))
    return float(np.clip(ev, -6.0, 8.0))


def discover_hdris(args: argparse.Namespace, assets: dict[str, Any], out_dir: Path) -> list[tuple[str, Path]]:
    """Assemble ordered list of (label, path) starting with Poly Haven baseline(s) followed by GTA VI EXRs."""
    entries: list[tuple[str, Path]] = []

    # 1. Poly Haven baseline HDRI(s)
    if args.baseline_hdri in assets.get("hdri", {}):
        entries.append((f"Baseline: {args.baseline_hdri}", Path(assets["hdri"][args.baseline_hdri])))
    elif Path(args.baseline_hdri).is_file():
        entries.append((f"Baseline: {Path(args.baseline_hdri).stem}", Path(args.baseline_hdri)))
    else:
        first_k, first_v = next(iter(assets["hdri"].items()))
        entries.append((f"Baseline: {first_k}", Path(first_v)))

    if args.extra_baseline and args.extra_baseline in assets.get("hdri", {}) and args.extra_baseline != args.baseline_hdri:
        entries.append((f"Baseline: {args.extra_baseline}", Path(assets["hdri"][args.extra_baseline])))

    # 2. Explicit --hdris label=path entries
    for spec in args.hdris or []:
        if "=" in spec:
            lbl, pstr = spec.split("=", 1)
        else:
            pstr = spec
            lbl = f"GTA6: {Path(pstr).stem}"
        p = Path(pstr)
        if not p.is_file():
            raise FileNotFoundError(f"HDRI not found: {p}")
        entries.append((lbl, p))

    # 3. Auto-discover from --hdri-dir (*.exr, *.hdr)
    if args.hdri_dir and args.hdri_dir.is_dir():
        found = sorted(
            [p for p in args.hdri_dir.iterdir() if p.is_file() and p.suffix.lower() in (".exr", ".hdr")]
        )
        for p in found:
            entries.append((f"GTA6: {p.stem}", p))

    # 4. Optional extra baseline + synthetic EXR dry-run if no GTA VI EXRs are present yet
    if args.synthetic_exr_dryrun:
        if "poly_haven_studio" in assets.get("hdri", {}) and args.baseline_hdri != "poly_haven_studio":
            entries.append(("Baseline: poly_haven_studio", Path(assets["hdri"]["poly_haven_studio"])))
        entries.extend(make_synthetic_test_exrs(out_dir / "dryrun_synthetic_exrs"))

    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdri-dir", type=Path, default=Path("./data/leonida4d/hdris"))
    parser.add_argument("--hdris", nargs="*", default=[], help="Optional explicit label=path or path list")
    parser.add_argument("--baseline-hdri", type=str, default="leadenhall_market", help="Poly Haven baseline key or path")
    parser.add_argument("--extra-baseline", type=str, default="poly_haven_studio", help="Optional second Poly Haven baseline key (empty to disable)")
    parser.add_argument("--pose-npz", type=Path, default=DEFAULT_SMOKE_BODY, help="SMPL-X body .npz (vertices_m, head_center_m, torso_center_m)")
    parser.add_argument("--frame-idx", type=int, default=8, help="Frame index inside pose-npz")
    parser.add_argument("--rig", choices=("e01_04", "cube15", "showcase4"), default="e01_04")
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--env-strength", type=float, default=1.0)
    parser.add_argument("--ev-mode", choices=("auto", "fixed"), default="auto")
    parser.add_argument("--exposure-ev", type=float, default=0.0)
    parser.add_argument("--look", type=str, default="AgX - Medium High Contrast")
    parser.add_argument("--no-table", action="store_true")
    parser.add_argument("--no-object", action="store_true")
    parser.add_argument("--synthetic-exr-dryrun", action="store_true", help="Also run synthetic Sunset+Night EXRs for pipeline verification")
    parser.add_argument("--out-dir", type=Path, default=Path("./data/leonida4d/handrender_bridge_out/hdri_comparison"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / ".cache"

    # Load read-only SMPL-X pose
    with np.load(args.pose_npz, allow_pickle=False) as z:
        verts_seq = z["vertices_m"].astype(np.float32)
        head_seq = z["head_center_m"].astype(np.float32)
        torso_seq = z["torso_center_m"].astype(np.float32)
        gender = str(z["gender"].item()) if "gender" in z.files else "female"

    fi = int(np.clip(args.frame_idx, 0, len(verts_seq) - 1))
    verts = verts_seq[fi]
    head_c = head_seq[fi]
    torso_c = torso_seq[fi]

    # Aim cleanly between hands and face for rich hand+face visibility
    with np.load("./third_party/handrender/smplx_topology_cache.npz", allow_pickle=False) as tc:
        l_idx = tc["left_hand_idx"].astype(np.int64)
        r_idx = tc["right_hand_idx"].astype(np.int64)
    l_hand_c = verts[l_idx].mean(axis=0)
    r_hand_c = verts[r_idx].mean(axis=0)
    hands_mid = 0.5 * (l_hand_c + r_hand_c)
    aim = 0.65 * hands_mid + 0.35 * head_c

    # Check tabletop Z (keep table just below hands if pose is seated tabletop, else below pelvis)
    min_hand_z = float(min(verts[l_idx, 2].min(), verts[r_idx, 2].min()))
    table_z = min(0.0, min_hand_z - 0.04)

    cameras = build_cameras_for_pose(args.rig, args.views, aim=aim, width=args.resolution, height=args.resolution)

    renderer = StandaloneSapienRenderer(
        width=args.resolution,
        height=args.resolution,
        spp=args.spp,
        bounces=6,
        cache_dir=cache_dir,
    )
    renderer.populate_smplx_tabletop_scene(
        verts_world=verts,
        torso_center_z=float(torso_c[2]),
        gender=gender,
        cuff_m=0.14,
        with_table=not args.no_table,
        with_object=not args.no_object,
        table_z=table_z,
    )

    hdri_list = discover_hdris(args, renderer.assets, args.out_dir)
    print(f"[HDRI Bridge] Rendering {len(hdri_list)} HDRIs x {len(cameras)} views @ {args.resolution}px, {args.spp} spp...", flush=True)

    # Render all HDRIs x all views in linear float32, collecting masks on first HDRI (geometry is identical!)
    raw_linear: list[np.ndarray] = []
    gains: list[float] = []
    row_meta: list[dict[str, Any]] = []
    masks_by_view: list[np.ndarray] = []
    max_reproj_err = 0.0

    for h_idx, (label, h_path) in enumerate(hdri_list):
        t_h = time.perf_counter()
        stats = renderer.set_hdri(h_path, strength=args.env_strength)
        view_hdrs: list[np.ndarray] = []
        for v_idx, cam in enumerate(cameras):
            hdr, sem, err = renderer.render_camera(cam)
            max_reproj_err = max(max_reproj_err, err)
            view_hdrs.append(hdr)
            if h_idx == 0:
                masks_by_view.append(sem)

        if args.ev_mode == "auto":
            ev = compute_auto_ev(view_hdrs[0], masks_by_view[0], target_mid=0.25)
        else:
            ev = float(args.exposure_ev)
        gain = 2.0 ** ev
        for hdr in view_hdrs:
            raw_linear.append(hdr)
            gains.append(gain)

        slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label.lower()).strip("_")
        row_meta.append(
            dict(
                label=label,
                slug=slug,
                path=str(h_path),
                stats=stats,
                exposure_ev=round(ev, 3),
                render_s=round(time.perf_counter() - t_h, 2),
            )
        )
        print(f"  [{h_idx+1}/{len(hdri_list)}] {label:28s} | EV={ev:+5.2f} | HDRI p50={stats['p50']:.3f} p99={stats['p99']:.2f} | {row_meta[-1]['render_s']:.2f}s", flush=True)

    # Batch AgX OCIO tonemapping
    t_tm = time.perf_counter()
    tonemapped = tonemap_agx_batch(raw_linear, gains, look=args.look)
    print(f"  AgX OCIO tonemapping ({len(tonemapped)} frames): {time.perf_counter()-t_tm:.2f}s", flush=True)

    # Save exact masks (shared across HDRIs because geometry & cameras are identical)
    mask_dir = args.out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_stats: list[dict[str, Any]] = []
    for v_idx, sem in enumerate(masks_by_view):
        lh = ((sem == 1).astype(np.uint8) * 255)
        rh = ((sem == 2).astype(np.uint8) * 255)
        sem_rgb = SEMANTIC_PALETTE[sem]
        Image.fromarray(lh).save(mask_dir / f"cam{v_idx}_left_hand.png")
        Image.fromarray(rh).save(mask_dir / f"cam{v_idx}_right_hand.png")
        Image.fromarray(sem).save(mask_dir / f"cam{v_idx}_ids.png")
        Image.fromarray(sem_rgb).save(mask_dir / f"cam{v_idx}_semantic.png")
        mask_stats.append(
            dict(
                view=v_idx,
                camera=cameras[v_idx]["name"],
                left_hand_px=int((sem == 1).sum()),
                right_hand_px=int((sem == 2).sum()),
                head_px=int((sem == 5).sum()),
                torso_px=int((sem == 7).sum()),
            )
        )

    # Save per-HDRI RGB PNGs & build Side-by-Side Comparison QA Grid
    n_h = len(hdri_list)
    n_v = len(cameras)
    tile_w = tile_h = args.resolution
    rows_imgs: list[Image.Image] = []

    for h_idx, meta in enumerate(row_meta):
        rgb_dir = args.out_dir / "rgb" / meta["slug"]
        rgb_dir.mkdir(parents=True, exist_ok=True)
        tiles: list[Image.Image] = []

        # Col 0: HDRI equirectangular preview + stats card
        thumb = make_hdri_thumbnail(Path(meta["path"]), size=(tile_w, tile_h // 2))
        card = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
        y_off = (tile_h - thumb.shape[0]) // 2 - 20
        card[y_off : y_off + thumb.shape[0], : thumb.shape[1]] = thumb
        card_im = draw_label_bar(
            card,
            meta["label"],
            f"EV={meta['exposure_ev']:+.2f} | p50={meta['stats']['p50']:.2f} p99={meta['stats']['p99']:.1f}",
        )
        draw = ImageDraw.Draw(card_im)
        _, f_reg = load_fonts()
        draw.text(
            (10, 40 + y_off + thumb.shape[0] + 10),
            f"Res: {meta['stats']['width']}x{meta['stats']['height']} | max={meta['stats']['max']:.1f}",
            fill=(190, 200, 215),
            font=f_reg,
        )
        draw.text(
            (10, 40 + y_off + thumb.shape[0] + 28),
            f"Mean RGB: ({meta['stats']['mean_rgb'][0]:.2f}, {meta['stats']['mean_rgb'][1]:.2f}, {meta['stats']['mean_rgb'][2]:.2f})",
            fill=(160, 175, 195),
            font=f_reg,
        )
        tiles.append(card_im)

        # Cols 1..V: Multi-view AgX RGB renders
        cam0_rgb = None
        for v_idx in range(n_v):
            rgb = tonemapped[h_idx * n_v + v_idx]
            Image.fromarray(rgb).save(rgb_dir / f"cam{v_idx}.png")
            if v_idx == 0:
                cam0_rgb = rgb
            c = cameras[v_idx]
            tiles.append(
                draw_label_bar(
                    rgb,
                    f"{c['name']}",
                    f"az={c['azimuth_deg']:+.0f} el={c['elev_deg']:.0f} r={c['radius_m']:.2f}m",
                )
            )

        # Last Col: Exact L/R Hand Mask Overlay on cam0
        ov = render_mask_overlay(cam0_rgb, masks_by_view[0], alpha=0.48)
        tiles.append(
            draw_label_bar(
                ov,
                "Exact L/R Hand Mask Overlay",
                f"L(green)={mask_stats[0]['left_hand_px']}px | R(red)={mask_stats[0]['right_hand_px']}px",
            )
        )

        # Assemble row horizontally
        row_w = sum(im.width for im in tiles) + 6 * (len(tiles) - 1)
        row_h = max(im.height for im in tiles)
        row_im = Image.new("RGB", (row_w, row_h), (10, 12, 16))
        x = 0
        for im in tiles:
            row_im.paste(im, (x, 0))
            x += im.width + 6
        rows_imgs.append(row_im)

    # Stack all HDRI rows vertically
    grid_w = max(im.width for im in rows_imgs)
    grid_h = sum(im.height for im in rows_imgs) + 8 * (len(rows_imgs) - 1)
    grid = Image.new("RGB", (grid_w, grid_h), (10, 12, 16))
    y = 0
    for im in rows_imgs:
        grid.paste(im, (0, y))
        y += im.height + 8
    qa_grid_path = args.out_dir / "qa_hdri_comparison_grid.png"
    grid.save(qa_grid_path)

    # Also save all-view mask QA strip using first HDRI
    mask_tiles = []
    for v_idx in range(n_v):
        ov = render_mask_overlay(tonemapped[v_idx], masks_by_view[v_idx], alpha=0.50)
        mask_tiles.append(
            draw_label_bar(
                ov,
                f"Mask QA: {cameras[v_idx]['name']}",
                f"L={mask_stats[v_idx]['left_hand_px']}px R={mask_stats[v_idx]['right_hand_px']}px",
            )
        )
    strip = Image.new("RGB", (sum(t.width for t in mask_tiles) + 6 * (len(mask_tiles) - 1), mask_tiles[0].height), (10, 12, 16))
    x = 0
    for t in mask_tiles:
        strip.paste(t, (x, 0))
        x += t.width + 6
    mask_qa_path = args.out_dir / "qa_masks_all_views.png"
    strip.save(mask_qa_path)

    summary = dict(
        pose_npz=str(args.pose_npz),
        frame_idx=fi,
        gender=gender,
        rig=args.rig,
        resolution=args.resolution,
        spp=args.spp,
        ev_mode=args.ev_mode,
        agx_look=args.look,
        max_camera_reproj_err_px=round(max_reproj_err, 6),
        hdris=row_meta,
        masks=mask_stats,
        cameras=[
            dict(
                name=c["name"],
                azimuth_deg=c["azimuth_deg"],
                elev_deg=c["elev_deg"],
                roll_deg=c["roll_deg"],
                radius_m=c["radius_m"],
                hfov_deg=c["hfov_deg"],
                K=c["K"].tolist(),
                R=c["R"].tolist(),
                t=c["t"].tolist(),
            )
            for c in cameras
        ],
        qa_grid=str(qa_grid_path),
        qa_masks=str(mask_qa_path),
        total_seconds=round(time.perf_counter() - t0, 2),
    )
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[HDRI Bridge] DONE in {summary['total_seconds']:.2f}s | max_reproj={max_reproj_err:.5f}px")
    print(f"  QA Grid:  {qa_grid_path}")
    print(f"  Mask QA:  {mask_qa_path}")
    print(f"  Summary:  {summary_path}")


if __name__ == "__main__":
    main()
