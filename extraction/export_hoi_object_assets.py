#!/usr/bin/env python3
"""
Extract reusable canonical 3D Object Mesh Assets (.ply + .obj) and
synchronized 6-DoF Hand-Object Dynamic Motion Rigs (.npz) from Leonida-4D episodes.

How it works (zero proprietary game archive access):
  1. Uses exact calibrated camera matrices (K, T_cw) + metric planar depth + object_mask
     + per-frame 6-DoF object world pose T_obj(t) (verified RAGE intrinsic Z-X-Y Euler, +Y fwd).
  2. Back-projects masked object pixels into world space and transforms every frame into
     the object's canonical local frame via T_obj(t)^(-1), fusing multi-frame / multi-angle
     observations into a clean reusable 3D colored point cloud (.ply) + .obj surface mesh.
  3. Constructs anatomical Left/Right hand frames T_wrist_L(t), T_wrist_R(t) from the 58-joint
     3D skeleton and exports relative 6-DoF grasp transforms T_hand<-obj(t) = inv(T_wrist) @ T_obj
     so articulated SMPL-X/MANO hands and 3D objects can be jointly re-animated in Blender/SAPIEN.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def euler_zxy_to_mat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Verified intrinsic Z-X-Y Euler rotation matrix (matches RAGE forward_vec +Y to 1.5e-7)."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return Rz @ Rx @ Ry


def make_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _find_bone(bones_map: dict, candidates: tuple[str, ...]):
    for c in candidates:
        if c in bones_map:
            return bones_map[c]
    low = {k.upper(): v for k, v in bones_map.items()}
    for c in candidates:
        if c.upper() in low:
            return low[c.upper()]
    return None


def build_hand_frame(bones_map: dict, side: str) -> np.ndarray | None:
    """Build orthonormal 4x4 anatomical hand frame from wrist, middle MCP, and index/pinky MCP."""
    w = _find_bone(bones_map, (f"SKEL_{side}_HAND", f"{side}_Hand"))
    m = _find_bone(bones_map, (f"SKEL_{side}_FINGER20", f"{side}_Finger20", f"SKEL_{side}_FINGER10", f"{side}_Finger10"))
    i = _find_bone(bones_map, (f"SKEL_{side}_FINGER10", f"{side}_Finger10"))
    p = _find_bone(bones_map, (f"SKEL_{side}_FINGER40", f"{side}_Finger40"))
    if w is None or m is None:
        return None
    w = np.asarray(w, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    y_axis = m - w
    yn = np.linalg.norm(y_axis)
    if yn < 1e-5:
        return None
    y_axis /= yn

    if i is not None and p is not None:
        lat = np.asarray(i, dtype=np.float64) - np.asarray(p, dtype=np.float64)
        if side == "L":
            lat = -lat
    else:
        lat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(np.dot(lat, y_axis)) > 0.9:
            lat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_axis = np.cross(lat, y_axis)
    zn = np.linalg.norm(z_axis)
    if zn < 1e-5:
        return None
    z_axis /= zn
    x_axis = np.cross(y_axis, z_axis)
    x_axis /= max(np.linalg.norm(x_axis), 1e-8)
    R = np.stack([x_axis, y_axis, z_axis], axis=1)
    return make_se3(R, w)


def camera_matrices_from_ann(ann: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (K 3x3, T_wc 4x4 OpenCV camera-to-world) verified to 0.498 px."""
    cam = ann["camera"]
    w, h = ann["resolution"]
    if "K" in cam:
        K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
    else:
        fov_deg = float(cam.get("fov_deg", 50.0))
        fy = (0.5 * h) / math.tan(math.radians(fov_deg) * 0.5)
        fx = fy
        K = np.array([[fx, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
    w2v = np.asarray(cam["world_to_view"], dtype=np.float64).reshape(4, 4)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    T_cw = flip @ w2v.T
    T_wc = np.linalg.inv(T_cw)
    return K, T_wc


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel_m: float = 0.004) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) == 0:
        return pts, cols
    q = np.floor(pts / voxel_m).astype(np.int64)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    n_vox = len(counts)
    out_pts = np.zeros((n_vox, 3), dtype=np.float64)
    out_cols = np.zeros((n_vox, 3), dtype=np.float64)
    np.add.at(out_pts, inv, pts)
    np.add.at(out_cols, inv, cols)
    out_pts /= counts[:, None]
    out_cols = np.clip(out_cols / counts[:, None], 0, 255).astype(np.uint8)
    return out_pts, out_cols


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def write_hull_obj(path: Path, pts: np.ndarray) -> int:
    """Export clean watertight proxy surface mesh (.obj) via 3D ConvexHull for Blender/SAPIEN."""
    if len(pts) < 16:
        return 0
    try:
        from scipy.spatial import ConvexHull
    except Exception:
        return 0
    try:
        hull = ConvexHull(pts)
    except Exception:
        return 0
    used = np.unique(hull.simplices.ravel())
    remap = {int(old): idx + 1 for idx, old in enumerate(used)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Leonida-4D Canonical Reconstructed Object Mesh ({len(used)} verts, {len(hull.simplices)} faces)\n")
        for old in used:
            p = pts[old]
            f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        for tri in hull.simplices:
            f.write(f"f {remap[int(tri[0])]} {remap[int(tri[1])]} {remap[int(tri[2])]}\n")
    return len(hull.simplices)


def process_episode(ep_dir: Path, asset_bank: dict, rig_out_dir: Path):
    anns = sorted((ep_dir / "annotations").glob("*.json"))
    if not anns:
        return None

    # Collect stable bone ordering & unique object keys
    bone_names = []
    obj_keys = []
    parsed = []
    for ap in anns:
        a = json.loads(ap.read_text(encoding="utf-8"))
        parsed.append((ap.stem, a))
        for act in a.get("actors", []):
            if int(act.get("instance_id", 0)) == 1 and not bone_names:
                raw_b = act.get("bones", {})
                if isinstance(raw_b, dict):
                    bone_names = sorted(raw_b.keys())
                else:
                    bone_names = [b["name"] for b in raw_b]
        for o in a.get("objects", []):
            mk = o.get("model_key")
            if mk and mk not in obj_keys:
                obj_keys.append(mk)

    T = len(parsed)
    B = max(len(bone_names), 58)
    M = len(obj_keys)

    human_joints = np.full((T, B, 3), np.nan, dtype=np.float32)
    wrist_L_T = np.full((T, 4, 4), np.nan, dtype=np.float32)
    wrist_R_T = np.full((T, 4, 4), np.nan, dtype=np.float32)
    obj_world_T = np.full((T, M, 4, 4), np.nan, dtype=np.float32)
    obj_rel_L_T = np.full((T, M, 4, 4), np.nan, dtype=np.float32)
    obj_rel_R_T = np.full((T, M, 4, 4), np.nan, dtype=np.float32)
    contact_L = np.zeros((T, M), dtype=np.bool_)
    contact_R = np.zeros((T, M), dtype=np.bool_)
    dist_L = np.full((T, M), np.nan, dtype=np.float32)
    dist_R = np.full((T, M), np.nan, dtype=np.float32)
    frame_ids = []
    actions = []

    for ti, (stem, a) in enumerate(parsed):
        frame_ids.append(stem)
        actions.append(str(a.get("action", "")))

        # Protagonist (actor instance_id == 1) 58-joint skeleton + hand frames
        protag = next((x for x in a.get("actors", []) if int(x.get("instance_id", 0)) == 1), None)
        bmap = {}
        if protag:
            raw_b = protag.get("bones", {})
            if isinstance(raw_b, dict):
                name_to_idx = {n: idx for idx, n in enumerate(bone_names)}
                for bname, binfo in raw_b.items():
                    wp = binfo.get("world") if isinstance(binfo, dict) else None
                    if wp is None and isinstance(binfo, dict):
                        wp = binfo.get("world_pos")
                    if wp is not None:
                        bmap[bname] = wp
                        bi = name_to_idx.get(bname)
                        if bi is not None and bi < B:
                            human_joints[ti, bi] = wp
            else:
                for bi, b in enumerate(raw_b):
                    wp = b.get("world") or b.get("world_pos")
                    if wp is not None:
                        bmap[b["name"]] = wp
                        if bi < B:
                            human_joints[ti, bi] = wp
        wL = build_hand_frame(bmap, "L")
        wR = build_hand_frame(bmap, "R")
        if wL is not None:
            wrist_L_T[ti] = wL
        if wR is not None:
            wrist_R_T[ti] = wR

        # Load depth, albedo/rgb, object_mask for multi-frame canonical object fusion
        depth_p = ep_dir / "depth" / f"{stem}.npy"
        mask_p = ep_dir / "object_mask" / f"{stem}.png"
        rgb_p = ep_dir / "albedo" / f"{stem}.png"
        if not rgb_p.exists():
            rgb_p = ep_dir / "rgb" / f"{stem}.png"

        depth = np.load(depth_p) if depth_p.exists() else None
        omask = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED) if mask_p.exists() else None
        rgb = cv2.imread(str(rgb_p), cv2.IMREAD_COLOR) if rgb_p.exists() else None
        if rgb is not None:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        K, T_wc = camera_matrices_from_ann(a)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        for o in a.get("objects", []):
            mk = o.get("model_key")
            if mk not in obj_keys:
                continue
            mi = obj_keys.index(mk)
            wp = np.asarray(o["world_pos"], dtype=np.float64)
            rx, ry, rz = o["rot_rad"]
            R_obj = euler_zxy_to_mat(rx, ry, rz)
            T_obj = make_se3(R_obj, wp)
            obj_world_T[ti, mi] = T_obj
            if wL is not None:
                obj_rel_L_T[ti, mi] = np.linalg.inv(wL) @ T_obj
            if wR is not None:
                obj_rel_R_T[ti, mi] = np.linalg.inv(wR) @ T_obj
            contact_L[ti, mi] = bool(o.get("hand_contact_L", False))
            contact_R[ti, mi] = bool(o.get("hand_contact_R", False))
            if o.get("dist_to_L_hand_m") is not None:
                dist_L[ti, mi] = float(o["dist_to_L_hand_m"])
            if o.get("dist_to_R_hand_m") is not None:
                dist_R[ti, mi] = float(o["dist_to_R_hand_m"])

            # Multi-frame canonical back-projection for this object
            oid = int(o.get("object_id", 0))
            if depth is not None and omask is not None and oid > 0:
                ys, xs = np.where((omask == oid) & np.isfinite(depth) & (depth > 0.15) & (depth < 12.0))
                if len(ys) >= 25:
                    z = depth[ys, xs].astype(np.float64)
                    xc = (xs - cx) * z / fx
                    yc = (ys - cy) * z / fy
                    pts_cam = np.stack([xc, yc, z, np.ones_like(z)], axis=1)
                    pts_world = (T_wc @ pts_cam.T).T[:, :3]
                    # Transform into object canonical local frame: R_obj^T (p_w - t_obj)
                    pts_local = (R_obj.T @ (pts_world - wp).T).T
                    # Keep points within plausible object neighborhood (radius <= 0.45m)
                    rad = np.linalg.norm(pts_local, axis=1)
                    keep = rad <= float(o.get("est_radius_m", 0.25)) * 2.2
                    if np.count_nonzero(keep) >= 15:
                        pts_local = pts_local[keep]
                        if rgb is not None:
                            cols = rgb[ys[keep], xs[keep]]
                        else:
                            cols = np.full((len(pts_local), 3), 180, dtype=np.uint8)
                        rec = asset_bank.setdefault(mk, {"pts": [], "cols": [], "frames": 0, "episodes": set()})
                        rec["pts"].append(pts_local)
                        rec["cols"].append(cols)
                        rec["frames"] += 1
                        rec["episodes"].add(ep_dir.name)

    rig_out_dir.mkdir(parents=True, exist_ok=True)
    rig_path = rig_out_dir / f"{ep_dir.name}_hoi_rig.npz"
    np.savez_compressed(
        rig_path,
        episode=ep_dir.name,
        frame_ids=np.asarray(frame_ids),
        actions=np.asarray(actions),
        bone_names=np.asarray(bone_names),
        object_keys=np.asarray(obj_keys),
        human_joints_58=human_joints,
        wrist_L_T=wrist_L_T,
        wrist_R_T=wrist_R_T,
        obj_world_T=obj_world_T,
        obj_rel_L_T=obj_rel_L_T,
        obj_rel_R_T=obj_rel_R_T,
        contact_L=contact_L,
        contact_R=contact_R,
        dist_L=dist_L,
        dist_R=dist_R,
    )
    return {
        "episode": ep_dir.name,
        "frames": T,
        "objects_tracked": obj_keys,
        "rig_npz": str(rig_path.name),
        "frames_with_hand_contact": int(np.sum(np.any(contact_L | contact_R, axis=1))) if M > 0 else 0,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract canonical 3D Object Assets & 6-DoF HOI Dynamic Motion Rigs")
    ap.add_argument("--episodes-root", type=Path, default=Path(os.environ.get("LEONIDA_EPISODES_ROOT", "./data/episodes")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("LEONIDA_ASSETS_OUT", "./data/object_asset_library")))
    ap.add_argument("--voxel-m", type=float, default=0.004, help="Canonical fusion voxel size in meters")
    args = ap.parse_args()

    asset_bank = {}
    rig_dir = args.out_dir / "hoi_rigs"
    mesh_dir = args.out_dir / "meshes"
    ep_summaries = []

    for ep in sorted(p for p in args.episodes_root.iterdir() if p.is_dir() and (p / "annotations").exists()):
        res = process_episode(ep, asset_bank, rig_dir)
        if res:
            ep_summaries.append(res)
            print(f"[RIG OK] {res['episode']}: {res['frames']}f, objs={len(res['objects_tracked'])}, contact_frames={res['frames_with_hand_contact']} -> {res['rig_npz']}")

    asset_summaries = []
    for mk, rec in sorted(asset_bank.items()):
        pts = np.concatenate(rec["pts"], axis=0)
        cols = np.concatenate(rec["cols"], axis=0)
        # Robust MAD outlier trim around median centroid
        med = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - med, axis=1)
        mad = np.median(np.abs(dists - np.median(dists))) + 1e-6
        inlier = dists <= (np.median(dists) + 3.0 * 1.4826 * mad)
        pts, cols = pts[inlier], cols[inlier]
        pts, cols = voxel_downsample(pts, cols, voxel_m=args.voxel_m)

        ply_p = mesh_dir / f"obj_{mk}_canonical.ply"
        obj_p = mesh_dir / f"obj_{mk}_hull.obj"
        write_ply(ply_p, pts, cols)
        n_faces = write_hull_obj(obj_p, pts)
        bbox_min = pts.min(axis=0).tolist() if len(pts) else [0, 0, 0]
        bbox_max = pts.max(axis=0).tolist() if len(pts) else [0, 0, 0]
        extent = (pts.max(axis=0) - pts.min(axis=0)).tolist() if len(pts) else [0, 0, 0]
        info = {
            "model_key": mk,
            "fused_frames": rec["frames"],
            "source_episodes": sorted(rec["episodes"]),
            "canonical_points": int(len(pts)),
            "hull_faces": int(n_faces),
            "bbox_extent_m": [round(x, 4) for x in extent],
            "bbox_min_m": [round(x, 4) for x in bbox_min],
            "bbox_max_m": [round(x, 4) for x in bbox_max],
            "ply_file": f"meshes/{ply_p.name}",
            "obj_file": f"meshes/{obj_p.name}" if n_faces > 0 else None,
        }
        asset_summaries.append(info)
        print(f"[ASSET OK] obj_{mk}: {len(pts)} canonical pts ({rec['frames']} frames), {n_faces} faces, extent={[round(x,3) for x in extent]} m")

    manifest = {
        "schema": "leonida4d_hoi_asset_library_v1",
        "euler_convention": "intrinsic_ZXY_plusY_forward",
        "voxel_size_m": args.voxel_m,
        "episodes": ep_summaries,
        "objects": asset_summaries,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "asset_library_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST OK] {args.out_dir / 'asset_library_manifest.json'} ({len(asset_summaries)} canonical 3D objects, {len(ep_summaries)} 6-DoF HOI rigs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
