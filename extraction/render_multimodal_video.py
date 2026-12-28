#!/usr/bin/env python3
"""
Render synchronized 1920x1080 8-Panel Multi-Modal Annotated MP4 Showcase Videos
for GTA VI HOI / Action / Intent Temporal Episodes!

Displays simultaneously on every frame:
  [1] RGB + 58-Joint 3D/2D Skeleton + 3D Held Object/Weapon Box + Intent/Control Badges
  [2] Hierarchical Masks (12 Body Parts + Bilateral L/R Hands + Electric-Yellow Held Weapon/Object)
  [3] Metric Depth (meters, Reverse-Z Turbo)
  [4] World Surface Normals (G-Buffer)
  [5] Intrinsic Diffuse Albedo
  [6] Dense 2D Optical Flow (HSV)
  [7] Skin SSS + Live Visibility / Hand-Object Contact / Ammo Telemetry
  [8] Live 3D Metric View (3D 58-Joint Skeleton + 3D Depth Surface Cloud + 3D Object Position!)
  + Bottom Scrolling Intent / Sub-Action Phase Timeline & Control Command Bar!
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

from process_dataset import BODY_EDGES, HAND_EDGES
from extract_hoi_modalities import colorize_hierarchical_mask, PART_PALETTE

PHASE_COLORS = {
    "idle": (90, 100, 120),
    "draw_weapon": (70, 170, 255),
    "aim_weapon": (255, 190, 50),
    "fire_weapon": (255, 65, 65),
    "reload_magazine": (185, 90, 255),
    "melee_strike": (255, 95, 55),
    "melee_approach": (245, 165, 60),
    "grasp_phone": (60, 220, 180),
    "selfie_pose": (80, 210, 110),
    "dance_motion": (95, 185, 255),
}


def render_3d_metric_view(actors: list, objects: list, depth_m: np.ndarray, rgb: np.ndarray, K: list,
                          inst_mask: np.ndarray, yaw_deg: float = 32.0, tw: int = 480, th: int = 450) -> np.ndarray:
    """Render a clean real-time 3D perspective view of the 3D 58-joint skeleton + 3D surface cloud + 3D object."""
    canvas = np.full((th, tw, 3), 16, dtype=np.uint8)
    # Gather primary 3D joints in camera-centric Y-up coordinates
    all_pts = []
    for a in actors:
        if int(a.get("instance_id", 0)) >= 100:
            continue
        for b in a.get("bones", {}).values():
            c = b.get("cam_3d")
            if c and c[2] < -0.1:
                all_pts.append([c[0], c[1], -c[2]])
    if not all_pts:
        cv2.putText(canvas, "3D Metric View (No 3D actors)", (20, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1)
        return canvas

    center = np.median(np.asarray(all_pts, dtype=np.float32), axis=0)
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    pitch = math.radians(-14.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_dist = 3.2
    focal = 430.0

    def proj(pts_xyz: np.ndarray):
        rel = pts_xyz - center[None, :]
        # Rotate yaw around Y (up) then pitch around X
        rx = rel[:, 0] * ca + rel[:, 2] * sa
        rz = -rel[:, 0] * sa + rel[:, 2] * ca
        ry = rel[:, 1]
        ry2 = ry * cp - rz * sp
        rz2 = ry * sp + rz * cp + cam_dist
        ok = rz2 > 0.25
        u = (rx / np.maximum(rz2, 0.25)) * focal + tw * 0.5
        v = (-ry2 / np.maximum(rz2, 0.25)) * focal + th * 0.52
        return u, v, rz2, ok

    # Draw subtle 3D metric ground grid (0.5m spacing)
    gy = float(np.min(np.asarray(all_pts)[:, 1])) - 0.05
    for g in np.linspace(-1.5, 1.5, 7):
        p1 = np.array([[center[0] + g, gy, center[2] - 1.5], [center[0] + g, gy, center[2] + 1.5]], dtype=np.float32)
        p2 = np.array([[center[0] - 1.5, gy, center[2] + g], [center[0] + 1.5, gy, center[2] + g]], dtype=np.float32)
        for seg in (p1, p2):
            u, v, _, ok = proj(seg)
            if ok.all():
                cv2.line(canvas, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), (38, 44, 56), 1, cv2.LINE_AA)

    # Splat sparse 3D colored depth surface point cloud of foreground humans!
    if depth_m is not None and K is not None and rgb is not None and inst_mask is not None and np.any(inst_mask > 0):
        fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
        sub = (inst_mask > 0) & (depth_m > 0.2) & (depth_m < 15.0)
        ys, xs = np.nonzero(sub[::6, ::6])
        if ys.size > 0:
            ys = ys * 6
            xs = xs * 6
            z = depth_m[ys, xs].astype(np.float32)
            px = (xs.astype(np.float32) - cx) * z / fx
            py = -(ys.astype(np.float32) - cy) * z / fy
            pts3 = np.stack([px, py, z], axis=-1)
            u, v, rz, ok = proj(pts3)
            ok &= (u >= 0) & (u < tw) & (v >= 0) & (v < th)
            if np.any(ok):
                order = np.argsort(-rz[ok])
                ui = u[ok][order].astype(np.int32)
                vi = v[ok][order].astype(np.int32)
                cols = rgb[ys[ok][order], xs[ok][order]]
                # Semi-dim surface mesh cloud so bright 3D skeleton pops cleanly over it!
                canvas[vi, ui] = (cols.astype(np.float32) * 0.55).astype(np.uint8)

    # Draw 3D 58-joint skeletons
    a_cols = {1: (255, 220, 70), 2: (70, 245, 220), 3: (120, 255, 120), 4: (255, 160, 80)}
    for a in actors:
        cid = int(a.get("instance_id", 0))
        if cid <= 0 or cid >= 100:
            continue
        bones = a.get("bones", {})
        col = a_cols.get(cid, (210, 150, 255))
        pts_map = {}
        for bname, binfo in bones.items():
            c = binfo.get("cam_3d")
            if c and c[2] < -0.1:
                u, v, _, ok = proj(np.array([[c[0], c[1], -c[2]]], dtype=np.float32))
                if ok[0] and -20 <= u[0] <= tw + 20 and -20 <= v[0] <= th + 20:
                    pts_map[bname] = (int(u[0]), int(v[0]))
        for ba, bb in BODY_EDGES:
            if ba in pts_map and bb in pts_map:
                cv2.line(canvas, pts_map[ba], pts_map[bb], col, 2, cv2.LINE_AA)
        for ba, bb in HAND_EDGES:
            if ba in pts_map and bb in pts_map:
                hcol = (50, 190, 255) if "_L_" in ba else (255, 80, 80)
                cv2.line(canvas, pts_map[ba], pts_map[bb], hcol, 1, cv2.LINE_AA)
        for bname, pt in pts_map.items():
            if "FINGER" not in bname:
                cv2.circle(canvas, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)

    # Draw 3D Object / Weapon Markers & Wireframe Boxes!
    for o in objects or []:
        c = o.get("cam_3d")
        if not c or c[2] >= -0.1:
            continue
        r = float(o.get("est_radius_m", 0.16)) * 0.65
        oc = np.array([c[0], c[1], -c[2]], dtype=np.float32)
        corners = np.array([[oc[0] + sx * r, oc[1] + sy * r, oc[2] + sz * r]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float32)
        u, v, _, ok = proj(corners)
        if ok.all():
            edges = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
            for i0, i1 in edges:
                cv2.line(canvas, (int(u[i0]), int(v[i0])), (int(u[i1]), int(v[i1])), (255, 255, 70), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(o.get("model_name", "obj"))[:18], (int(u[0]), max(20, int(v[0]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 90), 1, cv2.LINE_AA)

    return canvas


def build_episode_video(seq_dir: Path, out_mp4: Path, fps: float = 12.0, prefix_filter: str = ""):
    ann_dir = seq_dir / "annotations"
    ann_files = sorted(p for p in ann_dir.glob("*.json") if (not prefix_filter or p.name.startswith(prefix_filter)))
    if not ann_files:
        raise RuntimeError(f"No annotations found in {ann_dir} (filter={prefix_filter})")

    seg_path = seq_dir / "episode_segments.json"
    seg_data = json.loads(seg_path.read_text(encoding="utf-8")) if seg_path.exists() else None
    timeline_by_fid = {}
    if seg_data:
        for row in seg_data.get("frame_timeline", []):
            timeline_by_fid[row["frame_id"]] = row

    frames_dir = seq_dir / "_video_frames_tmp"
    if frames_dir.exists():
        import shutil
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    tw, th = 480, 450  # 4 x 2 grid = 1920 x 900 + 60px top header + 120px bottom intent/control timeline = 1920 x 1080!
    N = len(ann_files)

    # Pre-collect phase sequence for scrolling timeline bar
    phases = []
    for fp in ann_files:
        a = json.loads(fp.read_text(encoding="utf-8"))
        tl = timeline_by_fid.get(a["frame_id"], {})
        phases.append(tl.get("phase") or a.get("action") or "action")

    for idx, fp in enumerate(ann_files):
        a = json.loads(fp.read_text(encoding="utf-8"))
        fid = a["frame_id"]
        files = a.get("files", {})
        actors = a.get("actors", [])
        objects = a.get("objects", [])
        K = a.get("camera", {}).get("intrinsics_K")
        tl = timeline_by_fid.get(fid, {})

        def load_rgb(rel):
            if not rel: return None
            p = seq_dir / rel
            return np.array(Image.open(p).convert("RGB")) if p.exists() else None

        rgb = load_rgb(files.get("rgb"))
        depth_vis = load_rgb(f"depth_vis/{fid}.png")
        norm_vis = load_rgb(f"normal_vis/{fid}.png")
        albedo = load_rgb(files.get("albedo_png"))
        flow_vis = load_rgb(f"flow_vis/{fid}.png")
        skin_p = seq_dir / f"skin_mask/{fid}.png"
        skin_vis = None
        if skin_p.exists():
            sk = np.array(Image.open(skin_p).convert("L"))
            skin_vis = cv2.cvtColor(cv2.applyColorMap(sk, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

        depth_p = seq_dir / f"depth/{fid}.npy"
        depth_m = np.load(depth_p) if depth_p.exists() else None
        inst_p = seq_dir / f"instance_mask/{fid}.png"
        inst_mask = np.array(Image.open(inst_p)) if inst_p.exists() else None
        part_p = seq_dir / f"part_mask/{fid}.png"
        part_mask = np.array(Image.open(part_p)) if part_p.exists() else None
        obj_p = seq_dir / f"object_mask/{fid}.png"
        obj_mask = np.array(Image.open(obj_p)) if obj_p.exists() else None

        # Tile 1: RGB + 58-Bone Skeleton + Object 2D Box + Visibility color dots
        t1 = rgb.copy() if rgb is not None else np.zeros((1080, 1920, 3), dtype=np.uint8)
        h_im, w_im = t1.shape[:2]
        for actor in actors:
            cid = int(actor.get("instance_id", 0))
            if cid <= 0 or cid >= 100: continue
            bones = actor.get("bones", {})
            col = (255, 225, 60) if cid == 1 else (60, 235, 255)
            def g2(bn):
                b = bones.get(bn)
                if b and b.get("pixel_2d"):
                    return (int(b["pixel_2d"][0]), int(b["pixel_2d"][1]))
                return None
            for ba, bb in BODY_EDGES:
                pa, pb = g2(ba), g2(bb)
                if pa and pb: cv2.line(t1, pa, pb, col, 3, cv2.LINE_AA)
            for ba, bb in HAND_EDGES:
                pa, pb = g2(ba), g2(bb)
                if pa and pb:
                    hc = (40, 190, 255) if "_L_" in ba else (255, 70, 70)
                    cv2.line(t1, pa, pb, hc, 2, cv2.LINE_AA)
            for bn, bi in bones.items():
                p2 = g2(bn)
                if p2:
                    dc = (0, 255, 80) if bi.get("visible") else (255, 80, 0)
                    cv2.circle(t1, p2, 3 if "FINGER" in bn else 5, dc, -1, cv2.LINE_AA)
        for o in objects:
            bb = o.get("mask_bbox_xyxy")
            if bb:
                cv2.rectangle(t1, (bb[0], bb[1]), (bb[2], bb[3]), (255, 255, 60), 3)
                cv2.putText(t1, str(o.get("model_name", "OBJ"))[:22], (bb[0], max(28, bb[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 60), 2, cv2.LINE_AA)

        # Tile 2: Hierarchical Masks (12 Body Parts + L/R Hands + Held Weapon/Object)
        if part_mask is not None:
            t2 = colorize_hierarchical_mask(part_mask, obj_mask)
        else:
            t2 = load_rgb(f"instance_mask_vis/{fid}.png")

        # Tile 7: Skin SSS + Live Telemetry Overlay
        t7 = skin_vis.copy() if skin_vis is not None else np.full((1080, 1920, 3), 20, dtype=np.uint8)
        hero = next((x for x in actors if int(x.get("instance_id", 0)) == 1), {})
        hst = hero.get("state", {})
        hands = hero.get("hands_3d_derived", {})
        tel_lines = [
            f"INTENT : {tl.get('intent', a.get('action', '-'))}",
            f"PHASE  : {phases[idx]}",
            f"CMD    : {tl.get('control_cmd', '-')}",
            f"L-HAND : {hands.get('left', {}).get('state', '-')} ({hands.get('left', {}).get('pixels', 0)} px)",
            f"R-HAND : {hands.get('right', {}).get('state', '-')} ({hands.get('right', {}).get('pixels', 0)} px)",
            f"SHOOT={hst.get('is_shooting', False)} RELOAD={hst.get('is_reloading', False)} MELEE={hst.get('is_melee', False)}",
            f"AMMO={hst.get('ammo_rounds', '-')} / {hst.get('ammo_total', '-')} | OBJS={len(objects)}",
        ]
        for li, line in enumerate(tel_lines):
            cv2.putText(t7, line, (24, 110 + li * 54), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (240, 250, 255), 2, cv2.LINE_AA)

        # Tile 8: Live 3D Metric View (slowly orbiting camera angle!)
        yaw = 26.0 + 18.0 * math.sin(2.0 * math.pi * idx / max(N, 1))
        t8 = render_3d_metric_view(actors, objects, depth_m, rgb, K, inst_mask, yaw_deg=yaw, tw=tw, th=th)

        tiles_spec = [
            ("1. RGB + 58-Bone Skeleton + Object OBB", t1),
            ("2. Hierarchical Masks (Parts + L/R Hands + Obj)", t2),
            ("3. Metric Depth (meters, Reverse-Z)", depth_vis),
            ("4. World Surface Normals (G-Buffer)", norm_vis),
            ("5. Intrinsic Diffuse Albedo", albedo),
            ("6. Dense 2D Optical Flow (HSV)", flow_vis),
            ("7. Skin SSS + Live HOI/Control Telemetry", t7),
            ("8. Live 3D Metric Skeleton + Surface Mesh + OBB", t8),
        ]

        rendered = []
        for label, img in tiles_spec:
            if img is None:
                im = np.full((th, tw, 3), 20, dtype=np.uint8)
                cv2.putText(im, f"{label} (N/A)", (14, th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1)
            else:
                im = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) if img.shape[:2] != (th, tw) else img.copy()
                cv2.rectangle(im, (0, 0), (tw, 28), (10, 12, 18), -1)
                cv2.putText(im, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 242, 255), 1, cv2.LINE_AA)
            rendered.append(im)

        row1 = np.concatenate(rendered[0:4], axis=1)
        row2 = np.concatenate(rendered[4:8], axis=1)
        body = np.concatenate([row1, row2], axis=0)  # 900 x 1920

        # Top Header (60 x 1920)
        header = np.full((60, 1920, 3), 13, dtype=np.uint8)
        title = f"GTA6-MV-Bench Multi-Modal Episode | {seq_dir.name} | Frame {idx+1:02d}/{N:02d} ({fid}) | Phase: {phases[idx]}"
        cv2.putText(header, title, (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 228, 120), 2, cv2.LINE_AA)

        # Bottom Intent / Control Timeline HUD (120 x 1920)
        footer = np.full((120, 1920, 3), 16, dtype=np.uint8)
        bar_x0, bar_x1, bar_y0, bar_y1 = 24, 1896, 18, 56
        seg_w = (bar_x1 - bar_x0) / max(N, 1)
        for j, ph in enumerate(phases):
            x0 = int(bar_x0 + j * seg_w)
            x1 = int(bar_x0 + (j + 1) * seg_w) - 1
            col = PHASE_COLORS.get(ph, (85, 145, 220))
            if j == idx:
                col = (255, 255, 255)
            cv2.rectangle(footer, (x0, bar_y0), (max(x0 + 1, x1), bar_y1), col, -1)
        # Current playhead indicator
        px_cur = int(bar_x0 + (idx + 0.5) * seg_w)
        cv2.line(footer, (px_cur, bar_y0 - 6), (px_cur, bar_y1 + 6), (255, 75, 75), 3)
        # Legend & Control Pills
        pill_txt = (
            f"TASK: {tl.get('task', seq_dir.name)}   |   INTENT: {tl.get('intent', '-')}   |   "
            f"CONTROL: {tl.get('control_cmd', '-')}   |   "
            f"MASK LEGEND: Yellow=Head/Obj  Blue=Torso  Cyan=L-Hand  Red=R-Hand  Green=VisibleJoint  Orange=OccludedJoint"
        )
        cv2.putText(footer, pill_txt, (24, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (215, 225, 240), 1, cv2.LINE_AA)

        frame_1080p = np.concatenate([header, body, footer], axis=0)
        Image.fromarray(frame_1080p).save(frames_dir / f"frame_{idx:04d}.png")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Encode with WSL ffmpeg H.264 (universal Windows Media Player / Chrome / PowerPoint playback!)
    wsl_frames = "/mnt/" + frames_dir.drive[0].lower() + frames_dir.as_posix()[2:] + "/frame_%04d.png"
    wsl_out = "/mnt/" + out_mp4.drive[0].lower() + out_mp4.as_posix()[2:]
    cmd = [
        "wsl", "-e", "ffmpeg", "-y", "-framerate", str(fps),
        "-i", wsl_frames, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", wsl_out
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import shutil
    shutil.rmtree(frames_dir, ignore_errors=True)
    print(f"[VIDEO OK] {out_mp4} ({N} frames @ {fps} fps, 1920x1080 H.264)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", type=Path, required=True)
    ap.add_argument("--out-mp4", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--prefix", type=str, default="")
    args = ap.parse_args()
    build_episode_video(args.seq_dir, args.out_mp4, args.fps, args.prefix)


if __name__ == "__main__":
    main()
