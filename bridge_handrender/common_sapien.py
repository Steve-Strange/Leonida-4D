"""Shared standalone SAPIEN 3.0.3 Vulkan RT + AgX OCIO rendering utilities for GTA VI <-> HandRender bridge.

Read-only reuse of HandRender SMPL-X topology, Poly Haven textures/HDRIs, DexYCB objects,
and Blender 4.5.17's bundled PyOpenColorIO AgX color management. Never modifies any file
under ./third_party/handrender/ or ./data/handrender/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sapien as sp
import trimesh

HANDRENDER_ROOT = Path("./third_party/handrender")
HANDRENDER_ASSETS = Path("./data/handrender/assets")
SMPLX_MODELS_DIR = Path("./data/smplx/models")
TOPO_CACHE_PATH = HANDRENDER_ROOT / "smplx_topology_cache.npz"
SOURCE_SCHEDULE_PATH = HANDRENDER_ROOT / "rendering/config/source_schedule.json"
BLENDER_PYTHON = Path("/var/tmp/handrender/build/blender-4.5.17-linux-x64/4.5/python/bin/python3.11")
BLENDER_LIB = Path("/var/tmp/handrender/build/blender-4.5.17-linux-x64/lib")
BLENDER_OCIO = Path("/var/tmp/handrender/build/blender-4.5.17-linux-x64/4.5/datafiles/colormanagement/config.ocio")
DEFAULT_SMOKE_BODY = Path("./data/handrender/smoke_smplx/facedome_smoke_0001.npz")
DEFAULT_SMOKE_BODY_CROSS = Path("./data/handrender/smoke_smplx/facedome_smoke_0002.npz")
CALIBRATED_RIGS_JSON = Path(__file__).resolve().parent / "calibrated_rigs_summary.json"

# Exact SAPIEN <-> OpenCV camera matrix (identical to handrender bench_sapien.py / rgb_worker.py)
CAMERA_TO_CV = np.array(
    [[0.0, -1.0, 0.0, 0.0],
     [0.0,  0.0, -1.0, 0.0],
     [1.0,  0.0,  0.0, 0.0],
     [0.0,  0.0,  0.0, 1.0]],
    dtype=np.float64,
)
LAMP_TO_BLENDER = np.array(
    [[ 0.0, -1.0, 0.0, 0.0],
     [ 0.0,  0.0, 1.0, 0.0],
     [-1.0,  0.0, 0.0, 0.0],
     [ 0.0,  0.0, 0.0, 1.0]],
    dtype=np.float64,
)
PROBES = np.array(((0.0, 0.0, 0.4), (0.12, -0.07, 0.5), (-0.09, 0.10, 0.5)), dtype=np.float64)

# Semantic segmentation class IDs & RGB visualization palette
SEMANTIC_CLASSES = {
    "background": 0,
    "left_hand": 1,
    "right_hand": 2,
    "left_arm": 3,
    "right_arm": 4,
    "head": 5,
    "hair": 6,
    "torso": 7,
    "table": 8,
    "object": 9,
}
SEMANTIC_PALETTE = np.array([
    [18,  20,  26],   # 0 background
    [32, 235,  96],   # 1 left_hand (bright emerald)
    [255, 86,  48],   # 2 right_hand (bright vermilion)
    [64, 196, 224],   # 3 left_arm
    [235, 165, 64],   # 4 right_arm
    [245, 222, 110],  # 5 head
    [110,  78,  58],  # 6 hair
    [76, 122, 210],   # 7 torso / shirt
    [124, 108,  94],  # 8 table
    [212,  76, 224],  # 9 object
], dtype=np.uint8)


def localize_schedule_assets() -> dict[str, Any]:
    """Load read-only HandRender Poly Haven / ReplicaCAD asset catalog with resolved paths."""
    pipeline = HANDRENDER_ROOT / "rendering/pipeline"
    pilot = HANDRENDER_ROOT / "rendering/motion_pilot"

    def _loc(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: _loc(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_loc(x) for x in v]
        if isinstance(v, str) and v.startswith("@pipeline/"):
            return str(pipeline / v.removeprefix("@pipeline/"))
        if isinstance(v, str) and v.startswith("appearance_assets/"):
            return str(pilot / v)
        return v

    raw = json.loads(SOURCE_SCHEDULE_PATH.read_text())
    return _loc(raw["assets"])


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def world_to_camera_opencv(eye: np.ndarray, aim: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Build OpenCV world-to-camera rotation R matching handrender v2_rig.rotation()."""
    eye = np.asarray(eye, dtype=np.float64)
    aim = np.asarray(aim, dtype=np.float64)
    z_cam = unit(aim - eye)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_cam, up))) > 0.995:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_cam = unit(np.cross(z_cam, up))
    y_cam = np.cross(z_cam, x_cam)
    R_base = np.vstack([x_cam, y_cam, z_cam])
    a = math.radians(float(roll_deg))
    co, si = math.cos(a), math.sin(a)
    R_roll = np.array([[co, si, 0.0], [-si, co, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R_roll @ R_base


def make_orbit_camera(
    aim: np.ndarray,
    azimuth_deg: float,
    elev_deg: float,
    radius_m: float,
    hfov_deg: float,
    width: int,
    height: int,
    roll_deg: float = 0.0,
    name: str = "cam",
    near_m: float = 0.03,
    far_m: float = 50.0,
) -> dict[str, Any]:
    """Construct calibrated spherical orbit camera using HandRender v2_rig convention."""
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elev_deg))
    ray = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)], dtype=np.float64)
    aim = np.asarray(aim, dtype=np.float64)
    eye = aim + float(radius_m) * ray
    R = world_to_camera_opencv(eye, aim, roll_deg=roll_deg)
    t = -R @ eye
    f = (width / 2.0) / math.tan(math.radians(float(hfov_deg) / 2.0))
    K = np.array(
        [[f, 0.0, (width - 1.0) / 2.0],
         [0.0, f, (height - 1.0) / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return dict(
        name=name,
        K=K,
        R=R,
        t=t,
        eye=eye,
        aim=aim,
        near_m=near_m,
        far_m=far_m,
        width=int(width),
        height=int(height),
        azimuth_deg=float(azimuth_deg),
        elev_deg=float(elev_deg),
        roll_deg=float(roll_deg),
        radius_m=float(radius_m),
        hfov_deg=float(hfov_deg),
    )


def project_points(pts_w: np.ndarray, cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into (N, 2) OpenCV pixel coordinates + depth Z."""
    pts = np.asarray(pts_w, dtype=np.float64)
    p_c = pts @ cam["R"].T + cam["t"]
    z = p_c[:, 2]
    uv_h = p_c @ cam["K"].T
    uv = uv_h[:, :2] / np.maximum(uv_h[:, 2:3], 1e-6)
    return uv, z


def smooth_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex normals for a single frame (V, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    for c in range(3):
        np.add.at(vn, faces[:, c], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(norms, 1e-8)).astype(np.float32)


def _boundary_taper(sub_faces: np.ndarray, n_verts: int, n_rings: int = 2) -> np.ndarray:
    edges = np.vstack([sub_faces[:, [0, 1]], sub_faces[:, [1, 2]], sub_faces[:, [2, 0]]])
    e_sorted = np.sort(edges, axis=1)
    _, idx, cnt = np.unique(e_sorted, axis=0, return_index=True, return_counts=True)
    b_verts = np.unique(edges[idx[cnt == 1]])
    w = np.ones(n_verts, dtype=np.float32)
    if len(b_verts) == 0:
        return w
    cur = set(b_verts.tolist())
    w[list(cur)] = 0.12
    if n_rings >= 2:
        adj: dict[int, list[int]] = {}
        for a, b in e_sorted:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
        ring1 = {nb for v in cur for nb in adj.get(v, ()) if nb not in cur}
        if ring1:
            w[list(ring1)] = 0.55
    return w


def _expand_submesh(
    face_mask: np.ndarray,
    faces: np.ndarray,
    ft: np.ndarray,
    vt: np.ndarray,
    verts: np.ndarray,
    normals: np.ndarray,
    uv_scale: float = 1.0,
    offset_per_vert: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build SAPIEN-ready non-indexed triangle buffers (v, tris, n, uv) with Vulkan V-flip."""
    sub_f = faces[face_mask]
    sub_ft = ft[face_mask]
    if offset_per_vert is not None:
        v_eff = verts + normals * offset_per_vert[:, None]
    else:
        v_eff = verts
    flat_v_idx = sub_f.ravel()
    v_out = v_eff[flat_v_idx].astype(np.float32)
    n_out = normals[flat_v_idx].astype(np.float32)
    uv_out = (vt[sub_ft.ravel()] * float(uv_scale)).astype(np.float32)
    uv_out[:, 1] = 1.0 - uv_out[:, 1]
    tris = np.arange(len(v_out), dtype=np.uint32).reshape(-1, 3)
    return v_out, tris, n_out, uv_out


def build_smplx_anatomical_parts(
    verts_world: np.ndarray,
    torso_center_z: float,
    gender: str = "female",
    cuff_m: float = 0.14,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Partition a single SMPL-X (10475, 3) frame into watertight anatomical submeshes matching smplx_render.py."""
    with np.load(TOPO_CACHE_PATH, allow_pickle=False) as tc:
        l_idx = tc["left_hand_idx"].astype(np.int64)
        r_idx = tc["right_hand_idx"].astype(np.int64)
        l_hfaces = tc["left_hand_faces"].astype(bool)
        r_hfaces = tc["right_hand_faces"].astype(bool)
        non_hand = tc["non_hand_faces"].astype(bool)
        v_is_head = tc["v_is_head"].astype(bool)
        v_is_eye = tc["v_is_eye"].astype(bool)
        v_is_scalp = tc["v_is_scalp"].astype(bool)
        l_arm_v = tc["l_arm_v"].astype(bool)
        r_arm_v = tc["r_arm_v"].astype(bool)
        l_dist_wr = tc["l_dist_wr"].astype(np.float32)
        r_dist_wr = tc["r_dist_wr"].astype(np.float32)
        faces = tc["faces"].astype(np.int64)
        vt = tc["vt"].astype(np.float32)
        ft = tc["ft"].astype(np.int64)

    V = np.asarray(verts_world, dtype=np.float32)
    n_verts = V.shape[0]
    normals = smooth_vertex_normals(V, faces)

    v_is_lhand = np.zeros(n_verts, dtype=bool)
    v_is_lhand[l_idx] = True
    v_is_rhand = np.zeros(n_verts, dtype=bool)
    v_is_rhand[r_idx] = True

    head_all_f = non_hand & (v_is_head[faces].sum(axis=1) >= 2)
    eye_f = head_all_f & v_is_eye[faces].all(axis=1)
    head_skin_f = head_all_f & ~eye_f

    rem = non_hand & ~head_all_f
    arm_l_f = rem & (v_is_lhand[faces].any(axis=1) | (l_arm_v[faces].sum(axis=1) >= 2))
    arm_r_f = rem & ~arm_l_f & (v_is_rhand[faces].any(axis=1) | (r_arm_v[faces].sum(axis=1) >= 2))
    torso_base_f = rem & ~arm_l_f & ~arm_r_f

    hair_f = head_all_f & (v_is_scalp[faces].sum(axis=1) >= 2)
    hair_taper = _boundary_taper(faces[hair_f], n_verts, n_rings=2)
    hair_thick = 0.0085 if gender != "male" else 0.0055
    hair_off = hair_taper * hair_thick

    v_upper_torso = (~v_is_head) & (~l_arm_v) & (~r_arm_v) & (~v_is_lhand) & (~v_is_rhand) & (V[:, 2] >= float(torso_center_z) - 0.38)
    v_sleeve_l = l_arm_v & (l_dist_wr >= cuff_m)
    v_sleeve_r = r_arm_v & (r_dist_wr >= cuff_m)
    v_shirt = v_upper_torso | v_sleeve_l | v_sleeve_r
    shirt_f = non_hand & ~head_all_f & (v_shirt[faces].sum(axis=1) >= 2)
    shirt_taper = _boundary_taper(faces[shirt_f], n_verts, n_rings=2)
    shirt_off = shirt_taper * 0.0032

    parts = {
        "left_hand": _expand_submesh(l_hfaces, faces, ft, vt, V, normals, uv_scale=1.0),
        "right_hand": _expand_submesh(r_hfaces, faces, ft, vt, V, normals, uv_scale=1.0),
        "left_arm": _expand_submesh(arm_l_f, faces, ft, vt, V, normals, uv_scale=1.0),
        "right_arm": _expand_submesh(arm_r_f, faces, ft, vt, V, normals, uv_scale=1.0),
        "head": _expand_submesh(head_skin_f, faces, ft, vt, V, normals, uv_scale=1.0),
        "eyes": _expand_submesh(eye_f, faces, ft, vt, V, normals, uv_scale=1.0),
        "hair": _expand_submesh(hair_f, faces, ft, vt, V, normals, uv_scale=2.0, offset_per_vert=hair_off),
        "shirt": _expand_submesh(shirt_f, faces, ft, vt, V, normals, uv_scale=3.4, offset_per_vert=shirt_off),
        "lower_garment": _expand_submesh(torso_base_f, faces, ft, vt, V, normals, uv_scale=2.0),
    }
    return parts


def build_table_box_mesh(
    x_span: tuple[float, float] = (-0.65, 0.65),
    y_span: tuple[float, float] = (-0.36, 0.56),
    top_z: float = 0.0,
    thickness: float = 0.045,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a UV-mapped tabletop slab at z in [top_z - thickness, top_z]."""
    x0, x1 = x_span
    y0, y1 = y_span
    z0, z1 = top_z - thickness, top_z
    quads = [
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), [(0, 0), (1.3, 0), (1.3, 0.92), (0, 0.92)]),
        ([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)]),
        ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), [(0, 0), (1.3, 0), (1.3, 0.08), (0, 0.08)]),
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), [(0, 0), (1.3, 0), (1.3, 0.08), (0, 0.08)]),
        ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), [(0, 0), (0.92, 0), (0.92, 0.08), (0, 0.08)]),
        ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0), [(0, 0), (0.92, 0), (0.92, 0.08), (0, 0.08)]),
    ]
    vs, ns, uvs = [], [], []
    for pts, nrm, q_uv in quads:
        for tri in ((0, 1, 2), (0, 2, 3)):
            for i in tri:
                vs.append(pts[i])
                ns.append(nrm)
                uvs.append((q_uv[i][0], 1.0 - q_uv[i][1]))
    v_arr = np.asarray(vs, dtype=np.float32)
    n_arr = np.asarray(ns, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    tris = np.arange(len(v_arr), dtype=np.uint32).reshape(-1, 3)
    return v_arr, tris, n_arr, uv_arr


def load_dexycb_prop(
    rel_obj: str = "objects/sam3_v2/dexycb/007_tuna_fish_can/textured_simple.obj",
    xy: tuple[float, float] = (0.20, 0.22),
    top_z: float = 0.0,
    scale: float = 1.0,
    yaw_deg: float = 25.0,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Path | None]:
    """Load a read-only DexYCB prop mesh + albedo PNG positioned cleanly on the tabletop."""
    obj_path = HANDRENDER_ASSETS / rel_obj
    if not obj_path.is_file():
        obj_path = HANDRENDER_ROOT / rel_obj
    mesh = trimesh.load(obj_path, force="mesh", process=False)
    v = np.asarray(mesh.vertices, dtype=np.float64) * float(scale)
    f = np.asarray(mesh.faces, dtype=np.int64)
    cy = 0.5 * (v[:, :2].min(0) + v[:, :2].max(0))
    min_z = float(v[:, 2].min())
    a = math.radians(yaw_deg)
    Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    v = (v - np.array([cy[0], cy[1], min_z])) @ Rz.T + np.array([xy[0], xy[1], top_z + 0.001])
    vn = smooth_vertex_normals(v.astype(np.float32), f)
    flat_f = f.ravel()
    v_out = v[flat_f].astype(np.float32)
    n_out = vn[flat_f].astype(np.float32)
    if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None and len(mesh.visual.uv) == len(mesh.vertices):
        uv = np.asarray(mesh.visual.uv, dtype=np.float32)[flat_f].copy()
        uv[:, 1] = 1.0 - uv[:, 1]
    else:
        uv = np.zeros((len(v_out), 2), dtype=np.float32)
    tris = np.arange(len(v_out), dtype=np.uint32).reshape(-1, 3)
    tex_path = obj_path.parent / "texture_map.png"
    return (v_out, tris, n_out, uv), (tex_path if tex_path.is_file() else None)


def inspect_hdri_stats(path: Path) -> dict[str, Any]:
    """Read an .exr or .hdr equirectangular image and compute radiance statistics."""
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read HDRI image: {path}")
    img = np.nan_to_num(img, nan=0.0, posinf=1e4, neginf=0.0)
    img = np.maximum(img, 0.0).astype(np.float32)
    # OpenCV BGR -> Rec.709 luminance
    luma = 0.0722 * img[..., 0] + 0.7152 * img[..., 1] + 0.2126 * img[..., 2]
    log_mean = float(np.exp(np.mean(np.log(luma + 1e-4))))
    return dict(
        width=int(img.shape[1]),
        height=int(img.shape[0]),
        min=float(luma.min()),
        p50=float(np.percentile(luma, 50)),
        p95=float(np.percentile(luma, 95)),
        p99=float(np.percentile(luma, 99)),
        max=float(luma.max()),
        log_mean=log_mean,
        mean_rgb=[float(img[..., 2].mean()), float(img[..., 1].mean()), float(img[..., 0].mean())],
    )


def tonemap_agx_batch(
    linear_rgb_list: list[np.ndarray],
    gains: list[float],
    look: str = "AgX - Medium High Contrast",
) -> list[np.ndarray]:
    """Tonemap a batch of linear float32 (H, W, 3) frames using Blender 4.5.17's exact AgX OCIO config."""
    if not linear_rgb_list:
        return []
    scaled = [np.maximum(arr[..., :3].astype(np.float32) * float(g), 0.0) for arr, g in zip(linear_rgb_list, gains)]
    same_shape = len({a.shape for a in scaled}) == 1
    if BLENDER_PYTHON.is_file() and BLENDER_OCIO.is_file() and same_shape:
        stack = np.stack(scaled, axis=0).astype(np.float32)
        with tempfile.TemporaryDirectory(prefix="agx_ocio_") as td:
            in_npy = Path(td) / "in.npy"
            out_npy = Path(td) / "out.npy"
            np.save(in_npy, stack, allow_pickle=False)
            helper = (
                "import sys, numpy as np, PyOpenColorIO as ocio\n"
                "in_p, out_p, ocio_p, look = sys.argv[1:5]\n"
                "arr = np.load(in_p).astype(np.float32, copy=True)\n"
                "cfg = ocio.Config.CreateFromFile(ocio_p)\n"
                "vt = ocio.DisplayViewTransform(src='Linear Rec.709', display='sRGB', view='AgX')\n"
                "pipe = ocio.LegacyViewingPipeline()\n"
                "pipe.setDisplayViewTransform(vt)\n"
                "pipe.setLooksOverride(look)\n"
                "pipe.setLooksOverrideEnabled(True)\n"
                "cpu = pipe.getProcessor(cfg, cfg.getCurrentContext()).getDefaultCPUProcessor()\n"
                "for i in range(arr.shape[0]):\n"
                "    cpu.applyRGB(arr[i])\n"
                "np.clip(arr, 0.0, 1.0, out=arr)\n"
                "out = np.rint(arr * 255.0).astype(np.uint8)\n"
                "np.save(out_p, out, allow_pickle=False)\n"
            )
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["LD_LIBRARY_PATH"] = f"{BLENDER_LIB}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            proc = subprocess.run(
                [str(BLENDER_PYTHON), "-c", helper, str(in_npy), str(out_npy), str(BLENDER_OCIO), look],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and out_npy.is_file():
                out_stack = np.load(out_npy, allow_pickle=False)
                return [out_stack[i] for i in range(out_stack.shape[0])]

    results = []
    for x in scaled:
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
        srgb = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.maximum(y, 1e-8), 1.0 / 2.4) - 0.055)
        results.append(np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8))
    return results


def make_hdri_thumbnail(path: Path, size: tuple[int, int] = (256, 128)) -> np.ndarray:
    """Create a tonemapped equirectangular preview array (H, W, 3) uint8 of an .exr or .hdr file."""
    img = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        return np.full((size[1], size[0], 3), 30, dtype=np.uint8)
    img = np.nan_to_num(img, nan=0.0, posinf=1e4, neginf=0.0)
    rgb = np.maximum(img[..., ::-1], 0.0).astype(np.float32)
    rgb_small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    luma = 0.2126 * rgb_small[..., 0] + 0.7152 * rgb_small[..., 1] + 0.0722 * rgb_small[..., 2]
    med = float(np.percentile(luma, 60))
    gain = float(np.clip(0.25 / max(med, 1e-4), 1e-3, 1e3))
    return tonemap_agx_batch([rgb_small], [gain], look="AgX - Base Contrast")[0]


class StandaloneSapienRenderer:
    """Standalone SAPIEN 3.0.3 Vulkan RT + OptiX renderer with exact masks and HDRI hot-swapping."""

    def __init__(
        self,
        width: int = 512,
        height: int = 512,
        spp: int = 32,
        bounces: int = 6,
        cache_dir: Path | None = None,
    ):
        cv2.setNumThreads(1)
        self.width = int(width)
        self.height = int(height)
        self.r = sp.render
        self.r.set_camera_shader_dir("rt")
        self.r.set_ray_tracing_samples_per_pixel(int(spp))
        self.r.set_ray_tracing_path_depth(int(bounces))
        self.r.set_ray_tracing_denoiser("optix")
        self.rs = self.r.RenderSystem(sp.Device("cuda:0"))
        self.scene = sp.Scene([self.rs])
        self.scene.set_ambient_light([0.0, 0.0, 0.0])
        self.camera = self.scene.add_camera("bridge_cam", self.width, self.height, 0.8, 0.03, 50.0)
        self.camera.set_property("toneMapper", 1)
        self.camera.set_property("exposure", 1.0)

        self.cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix="gta6_bridge_sapien_"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._textures: dict[tuple[str, bool], Any] = {}
        self._cubemaps: dict[str, Any] = {}
        self._entities: list[Any] = []
        self.entity_class_map: dict[int, int] = {}
        self.assets = localize_schedule_assets()

    def clear_geometry(self) -> None:
        for ent in self._entities:
            self.scene.remove_entity(ent)
        self._entities.clear()
        self.entity_class_map.clear()

    def load_texture_2d(self, path: str | Path, srgb: bool, max_dim: int = 1024) -> Any:
        key = (str(path), bool(srgb))
        if key in self._textures:
            return self._textures[key]
        with Image.open(path) as im:
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        tex = self.r.RenderTexture2D(arr, "R8G8B8A8Unorm", mipmap_levels=4, srgb=srgb)
        self._textures[key] = tex
        return tex

    def make_material(
        self,
        base_color: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
        roughness: float = 0.55,
        metallic: float = 0.0,
        specular: float = 0.5,
        color_map: str | Path | None = None,
        normal_map: str | Path | None = None,
        roughness_map: str | Path | None = None,
    ) -> Any:
        mat = self.r.RenderMaterial(
            base_color=list(base_color),
            roughness=float(roughness),
            metallic=float(metallic),
            specular=float(specular),
        )
        if color_map and Path(color_map).is_file():
            mat.base_color_texture = self.load_texture_2d(color_map, srgb=True)
        if normal_map and Path(normal_map).is_file():
            mat.normal_texture = self.load_texture_2d(normal_map, srgb=False)
        if roughness_map and Path(roughness_map).is_file():
            mat.roughness_texture = self.load_texture_2d(roughness_map, srgb=False)
        return mat

    def add_mesh(
        self,
        name: str,
        mesh_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        material: Any,
        semantic_class: str,
    ) -> Any:
        v, tris, n, uv = mesh_tuple
        ent = sp.Entity()
        ent.name = name
        body = self.r.RenderBodyComponent()
        shape = self.r.RenderShapeTriangleMesh(v, tris, n, uv, material)
        body.attach(shape)
        ent.add_component(body)
        self.scene.add_entity(ent)
        self._entities.append(ent)
        self.entity_class_map[int(ent.per_scene_id)] = int(SEMANTIC_CLASSES[semantic_class])
        return ent

    def populate_smplx_tabletop_scene(
        self,
        verts_world: np.ndarray,
        torso_center_z: float,
        gender: str = "female",
        cuff_m: float = 0.14,
        with_table: bool = True,
        with_object: bool = True,
        table_z: float = 0.0,
        sleeve_asset: str = "denim_fabric_05",
        table_asset: str = "handquery_plywood_2k",
    ) -> None:
        """Populate scene with watertight SMPL-X human + PBR cloth + wood table + DexYCB prop."""
        self.clear_geometry()

        skin_mat = self.make_material(
            base_color=(0.66, 0.45, 0.36, 1.0),
            roughness=0.52,
            metallic=0.0,
            specular=0.38,
        )
        eye_mat = self.make_material(base_color=(0.03, 0.022, 0.016, 1.0), roughness=0.14, specular=0.8)
        hair_mat = self.make_material(base_color=(0.045, 0.030, 0.020, 1.0), roughness=0.78, specular=0.25)
        pants_mat = self.make_material(base_color=(0.06, 0.07, 0.095, 1.0), roughness=0.86, specular=0.18)

        sleeve_spec = self.assets.get("sleeve", {}).get(sleeve_asset, {}).get("maps", {})
        shirt_mat = self.make_material(
            base_color=(0.82, 0.85, 0.90, 1.0),
            roughness=0.85,
            specular=0.20,
            color_map=sleeve_spec.get("color", {}).get("path"),
            normal_map=sleeve_spec.get("normal", {}).get("path"),
            roughness_map=sleeve_spec.get("roughness", {}).get("path"),
        )

        parts = build_smplx_anatomical_parts(verts_world, torso_center_z=torso_center_z, gender=gender, cuff_m=cuff_m)
        part_specs = [
            ("left_hand", skin_mat, "left_hand"),
            ("right_hand", skin_mat, "right_hand"),
            ("left_arm", skin_mat, "left_arm"),
            ("right_arm", skin_mat, "right_arm"),
            ("head", skin_mat, "head"),
            ("eyes", eye_mat, "head"),
            ("hair", hair_mat, "hair"),
            ("shirt", shirt_mat, "torso"),
            ("lower_garment", pants_mat, "torso"),
        ]
        for pname, mat, sem in part_specs:
            if len(parts[pname][0]) > 0:
                self.add_mesh(f"smplx_{pname}", parts[pname], mat, sem)

        if with_table:
            tbl_spec = self.assets.get("table", {}).get(table_asset, {})
            tbl_mat = self.make_material(
                base_color=(0.95, 0.93, 0.90, 1.0),
                roughness=0.62,
                specular=0.35,
                color_map=tbl_spec.get("diff"),
                normal_map=tbl_spec.get("nor_gl"),
                roughness_map=tbl_spec.get("rough"),
            )
            tbl_mesh = build_table_box_mesh(top_z=table_z)
            self.add_mesh("tabletop", tbl_mesh, tbl_mat, "table")

        if with_object:
            prop_mesh, tex_path = load_dexycb_prop(xy=(0.22, 0.20), top_z=table_z, scale=0.90, yaw_deg=30.0)
            prop_mat = self.make_material(
                base_color=(1.0, 1.0, 1.0, 1.0),
                roughness=0.38,
                metallic=0.18,
                specular=0.60,
                color_map=tex_path,
            )
            self.add_mesh("dexycb_prop", prop_mesh, prop_mat, "object")

    def set_hdri(self, path: str | Path, strength: float = 1.0) -> dict[str, Any]:
        """Load any equirectangular .exr or .hdr HDRI into SAPIEN's environment cubemap (cached as .ktx)."""
        src = Path(path).resolve()
        stats = inspect_hdri_stats(src)
        st = src.stat()
        key = hashlib.sha256(f"{src}:{st.st_size}:{st.st_mtime_ns}:{strength:.6f}".encode()).hexdigest()[:20]
        if key not in self._cubemaps:
            ktx_path = self.cache_dir / f"env_{key}.ktx"
            if ktx_path.is_file():
                cm = self.r.RenderCubemap(str(ktx_path))
            else:
                img = cv2.imread(str(src), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
                img = np.nan_to_num(img, nan=0.0, posinf=1e4, neginf=0.0)
                img = np.maximum(img * float(strength), 0.0).astype(np.float32)
                tmp_hdr = self.cache_dir / f"env_{key}.hdr"
                if not cv2.imwrite(str(tmp_hdr), img):
                    raise OSError(f"Failed to write scaled HDR for {src}")
                cm = self.r.RenderCubemap(str(tmp_hdr))
                try:
                    tmp_ktx = self.cache_dir / f"env_{key}.partial.ktx"
                    cm.export(str(tmp_ktx))
                    tmp_ktx.replace(ktx_path)
                    tmp_hdr.unlink(missing_ok=True)
                except Exception:
                    pass
            self._cubemaps[key] = cm
        self.scene.set_environment_map(self._cubemaps[key])
        return stats

    def render_camera(self, cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
        """Render linear HdrColor (H, W, 3) float32 + semantic mask (H, W) uint8 + calibration drift (px)."""
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        eye = np.asarray(cam["eye"], dtype=np.float64)
        self.camera.set_perspective_parameters(
            float(cam["near_m"]),
            float(cam["far_m"]),
            float(K[0, 0]),
            float(K[1, 1]),
            float(K[0, 2]) + 0.5,
            float(K[1, 2]) + 0.5,
            float(K[0, 1]),
        )
        T_w_c = np.eye(4, dtype=np.float64)
        T_w_c[:3, :3] = R.T
        T_w_c[:3, 3] = eye
        self.camera.entity.set_pose(sp.Pose(T_w_c @ CAMERA_TO_CV))
        self.scene.update_render()

        extr = self.camera.get_extrinsic_matrix().astype(np.float64)
        intr = self.camera.get_intrinsic_matrix().astype(np.float64)
        intr[:2, 2] -= 0.5
        expected = PROBES @ K.T
        actual = ((PROBES @ R + eye) @ extr[:, :3].T + extr[:, 3]) @ intr.T
        reproj_err = float(np.max(np.abs(actual[:, :2] / actual[:, 2:] - expected[:, :2] / expected[:, 2:])))
        if reproj_err >= 0.05:
            raise ValueError(f"SAPIEN camera calibration drift {reproj_err:.5f} px")

        self.camera.take_picture()
        hdr_rgba = np.asarray(self.camera.get_picture("HdrColor"), dtype=np.float32)
        seg_raw = np.asarray(self.camera.get_picture("Segmentation"), dtype=np.uint32)
        ent_ids = seg_raw[..., 1]
        sem_mask = np.zeros(ent_ids.shape, dtype=np.uint8)
        for eid, cid in self.entity_class_map.items():
            sem_mask[ent_ids == eid] = cid
        return hdr_rgba[..., :3].copy(), sem_mask, reproj_err


def render_mask_overlay(rgb_u8: np.ndarray, sem_mask: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """Blend exact L/R hand masks (bright green/red) + subtle arm tints & crisp contours onto RGB."""
    out = rgb_u8.astype(np.float32).copy()
    for cid, a in ((1, alpha), (2, alpha), (3, 0.22), (4, 0.22)):
        m = sem_mask == cid
        if np.any(m):
            color = SEMANTIC_PALETTE[cid].astype(np.float32)
            out[m] = out[m] * (1.0 - a) + color * a
    for cid, col in ((1, (80, 255, 110)), (2, (255, 95, 50))):
        m = (sem_mask == cid).astype(np.uint8)
        if m.any():
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, col, 2)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_fonts() -> tuple[Any, Any]:
    try:
        f_bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        f_reg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        return f_bold, f_reg
    except Exception:
        d = ImageFont.load_default()
        return d, d


def draw_label_bar(img_u8: np.ndarray, text: str, subtext: str = "") -> Image.Image:
    """Attach a crisp dark annotation header above a tile image."""
    H, W = img_u8.shape[:2]
    bar_h = 40 if subtext else 24
    canvas = Image.new("RGB", (W, H + bar_h), (18, 20, 26))
    canvas.paste(Image.fromarray(img_u8), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    f_bold, f_reg = load_fonts()
    draw.text((8, 4), text, fill=(242, 245, 250), font=f_bold)
    if subtext:
        draw.text((8, 22), subtext, fill=(175, 185, 200), font=f_reg)
    return canvas
