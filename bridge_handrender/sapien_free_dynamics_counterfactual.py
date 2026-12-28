#!/usr/bin/env python3
"""SAPIEN 3.0.3 Free-Dynamics Gravity Verification + Counterfactual Open-CAD Asset Swapping.

Part A of Leonida-4D 4D HOI Physics & Causal Contact Evaluation:
  1. Counterfactual Open-CAD Swapping (1 real GTA VI human trajectory `ep03` -> 5 diverse
     parametric watertight open-source CAD objects x 3 GTA VI 360-degree HDRIs):
       - slim_smartphone : 8.7 x 1.0 x 15.0 cm rounded-bevel titanium phone + OLED + lenses
       - thick_actioncam : 7.2 x 2.6 x 11.5 cm rugged handheld action-cam + lens barrel + LCD
       - soda_can        : dia 6.6 x 12.2 cm cylindrical brushed aluminum beverage can
       - wide_tablet     : 11.2 x 1.2 x 16.5 cm wide mini-tablet / field notebook
       - compact_tool    : 6.8 x 3.4 x 10.5 cm chunky industrial battery-pack / radio tool
  2. Stage-C Differentiable Exact-SDF + Force-Closure Physics Refinement (libigl pseudonormal
     SDF autograd + antipodal/tripod CoM opposition + temporal smoothness + anatomical limits).
  3. SAPIEN 3.0.3 PhysX Free-Dynamics Gravity Verification (240 Hz, -9.81 m/s^2 gravity,
     mass in {0.15, 0.30} kg, friction mu in {0.6, 0.9}, 1.0 s duration) comparing Before
     (Raw IK) vs After (Stage-C SDF) via identical intrinsic hand-centric PD-compliant finger
     and palm collision capsules, plus Exact 6D Ferrari-Canny Force-Closure Margin epsilon.
  4. Photorealistic SAPIEN 3.0.3 Vulkan RT + OptiX + Blender AgX OCIO showcase rendering and
     multi-view Exp 5 causal ablation dataset export (with exact Z-buffered 2D contact masks,
     778-vertex exact SDF & coarse OBB labels, and 5-fingertip distance targets).

Usage (multi-GPU parallel across GPUs 0-3):
  python sapien_free_dynamics_counterfactual.py --stage init --out-dir ./out/sapien_counterfactual
  CUDA_VISIBLE_DEVICES=0 python sapien_free_dynamics_counterfactual.py --stage worker --object slim_smartphone ...
  python sapien_free_dynamics_counterfactual.py --stage aggregate --out-dir ./out/sapien_counterfactual
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import igl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sapien
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
import trimesh


# =============================================================================
# 1. Five Diverse Parametric Watertight Open-Source CAD Objects
# =============================================================================

OBJECT_SPECS: dict[str, dict[str, Any]] = {
    "slim_smartphone": {
        "display_name": "Slim Smartphone",
        "dim_label": "8.7x1.0x15.0 cm",
        "kind": "slab",
        "dims": (0.087, 0.010, 0.150),
        "center_offset": (0.006, 0.004, -0.004),
        "corner_r": 0.011,
        "bevel_r": 0.0024,
        "split": "train",
        "grasp_mode": "tripod_wrap",
    },
    "thick_actioncam": {
        "display_name": "Thick Action-Cam",
        "dim_label": "7.2x2.6x11.5 cm",
        "kind": "slab",
        "dims": (0.072, 0.026, 0.115),
        "center_offset": (0.006, 0.006, -0.005),
        "corner_r": 0.010,
        "bevel_r": 0.0045,
        "split": "train",
        "grasp_mode": "tripod_wrap",
    },
    "soda_can": {
        "display_name": "Soda Can",
        "dim_label": "Dia 6.6x12.2 cm",
        "kind": "cylinder",
        "radius": 0.033,
        "height": 0.122,
        "center_offset": (0.008, 0.014, -0.005),
        "split": "test_unseen",
        "grasp_mode": "tripod_wrap",
    },
    "wide_tablet": {
        "display_name": "Wide Mini-Tablet",
        "dim_label": "11.2x1.2x16.5 cm",
        "kind": "slab",
        "dims": (0.112, 0.012, 0.165),
        "center_offset": (0.008, 0.004, -0.004),
        "corner_r": 0.012,
        "bevel_r": 0.0025,
        "split": "train",
        "grasp_mode": "tripod_wrap",
    },
    "compact_tool": {
        "display_name": "Compact Tool Box",
        "dim_label": "6.8x3.4x10.5 cm",
        "kind": "slab",
        "dims": (0.068, 0.034, 0.105),
        "center_offset": (0.008, 0.010, -0.005),
        "corner_r": 0.007,
        "bevel_r": 0.0040,
        "split": "test_unseen",
        "grasp_mode": "tripod_wrap",
    },
}

BASE_CENTER_XYZ = (-0.0054, -0.0065, 0.0300)

HDRI_FILES = {
    "midday": "leonida_beach_midday.hdr",
    "sunset": "leonida_cafe_goldenhour.hdr",
    "neon_night": "leonida_strip_neon_night.hdr",
}


def _make_label_texture(path: Path, bg_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int], title: str, sub: str) -> Path:
    """Create a crisp procedural PBR albedo texture for CAD visual parts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = 512, 512
    arr = np.zeros((th, tw, 3), dtype=np.uint8)
    yy = np.linspace(0.0, 1.0, th)[:, None]
    for c in range(3):
        arr[:, :, c] = np.clip(bg_rgb[c] * (0.78 + 0.30 * (1.0 - yy)), 0, 255).astype(np.uint8)
    # Accent stripe
    arr[int(th * 0.36):int(th * 0.62), :, :] = accent_rgb
    arr[int(th * 0.34):int(th * 0.36), :, :] = (242, 244, 248)
    arr[int(th * 0.62):int(th * 0.64), :, :] = (242, 244, 248)
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    try:
        f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
        f2 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    draw.text((38, int(th * 0.40)), title, fill=(248, 250, 255), font=f1)
    draw.text((40, int(th * 0.52)), sub, fill=(230, 236, 245), font=f2)
    im.save(path)
    return path


def _build_cylinder_watertight(center_xyz: tuple[float, float, float], radius: float, height: float, sections: int = 44) -> trimesh.Trimesh:
    """Build a 100% watertight, smooth-chamfered beverage can cylinder aligned to Z."""
    cx, cy, cz = center_xyz
    # Tapered beverage can profile (r, z) from bottom rim to top rim
    h2 = height / 2.0
    prof = [
        (radius * 0.84, -h2),
        (radius * 0.94, -h2 + 0.004),
        (radius * 1.00, -h2 + 0.010),
        (radius * 1.00, -h2 * 0.35),
        (radius * 1.00, +h2 * 0.35),
        (radius * 1.00, +h2 - 0.011),
        (radius * 0.91, +h2 - 0.003),
        (radius * 0.87, +h2),
    ]
    angs = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    verts: list[list[float]] = []
    ring_starts: list[int] = []
    for r, z in prof:
        ring_starts.append(len(verts))
        for a in angs:
            verts.append([cx + r * math.cos(a), cy + r * math.sin(a), cz + z])
    faces: list[list[int]] = []
    for ri in range(len(prof) - 1):
        s0, s1 = ring_starts[ri], ring_starts[ri + 1]
        for j in range(sections):
            jn = (j + 1) % sections
            faces.append([s0 + j, s0 + jn, s1 + jn])
            faces.append([s0 + j, s1 + jn, s1 + j])
    # Bottom cap (-Z outward normal)
    c_bot = len(verts)
    verts.append([cx, cy, cz - h2])
    s0 = ring_starts[0]
    for j in range(sections):
        jn = (j + 1) % sections
        faces.append([s0 + j, c_bot, s0 + jn])
    # Top cap (+Z outward normal)
    c_top = len(verts)
    verts.append([cx, cy, cz + h2])
    s_top = ring_starts[-1]
    for j in range(sections):
        jn = (j + 1) % sections
        faces.append([s_top + j, s_top + jn, c_top])

    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=True)
    mesh = mesh.subdivide()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def build_counterfactual_cad_object(
    obj_name: str,
    mesh_dir: Path,
    tex_dir: Path,
    build_rounded_slab_fn,
    build_smartphone_fn,
) -> tuple[trimesh.Trimesh, list[dict[str, Any]], dict[str, Any]]:
    """Construct one of the 5 diverse open-source parametric watertight CAD objects + PBR visual parts."""
    spec = OBJECT_SPECS[obj_name]
    off = spec["center_offset"]
    center = (BASE_CENTER_XYZ[0] + off[0], BASE_CENTER_XYZ[1] + off[1], BASE_CENTER_XYZ[2] + off[2])
    cx, cy, cz = center
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)
    out_obj = mesh_dir / f"cad_{obj_name}_watertight.obj"

    if obj_name == "slim_smartphone":
        body_mesh, visual_parts, info = build_smartphone_fn(out_obj, tex_dir, center_xyz=center, dims=spec["dims"])
        info["object_name"] = obj_name
        info["display_name"] = spec["display_name"]
        info["split"] = spec["split"]
        return body_mesh, visual_parts, info

    visual_parts: list[dict[str, Any]] = []

    if obj_name == "thick_actioncam":
        W, D, H = spec["dims"]
        body_mesh = build_rounded_slab_fn(center, spec["dims"], corner_r=spec["corner_r"], bevel_r=spec["bevel_r"], n_arc=10, subdivide=True)
        body_mesh.export(str(out_obj))
        # Matte dark-graphite rugged camera body
        visual_parts.append(dict(
            name="actioncam_body", mesh=body_mesh,
            base_color=(0.11, 0.13, 0.16, 1.0), roughness=0.42, metallic=0.35, specular=0.65, color_map=None,
        ))
        # Red anodized record button on top (+Z)
        btn = trimesh.creation.cylinder(radius=0.008, height=0.004, sections=24)
        btn.apply_translation([cx + W * 0.24, cy, cz + H / 2.0 + 0.002])
        visual_parts.append(dict(
            name="actioncam_rec_btn", mesh=btn,
            base_color=(0.82, 0.12, 0.10, 1.0), roughness=0.25, metallic=0.60, specular=0.80, color_map=None,
        ))
        # Protruding wide-angle lens barrel on +Y face (purely visual)
        Rx = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
        barrel = trimesh.creation.cylinder(radius=0.019, height=0.009, sections=32)
        barrel.apply_transform(Rx)
        barrel.apply_translation([cx - W * 0.12, cy + D / 2.0 + 0.004, cz + H * 0.18])
        visual_parts.append(dict(
            name="actioncam_lens_barrel", mesh=barrel,
            base_color=(0.20, 0.22, 0.26, 1.0), roughness=0.20, metallic=0.88, specular=0.90, color_map=None,
        ))
        optic = trimesh.creation.cylinder(radius=0.014, height=0.0095, sections=28)
        optic.apply_transform(Rx)
        optic.apply_translation([cx - W * 0.12, cy + D / 2.0 + 0.0045, cz + H * 0.18])
        visual_parts.append(dict(
            name="actioncam_optic", mesh=optic,
            base_color=(0.02, 0.05, 0.12, 1.0), roughness=0.05, metallic=0.15, specular=1.0, color_map=None,
        ))
        # Rear viewfinder LCD on -Y face
        lcd_tex = _make_label_texture(tex_dir / "actioncam_lcd.png", (18, 28, 42), (28, 128, 185), "4K 120", "WIDE HDR")
        sw, sh = W - 0.012, H * 0.64
        y_s = cy - D / 2.0 - 0.0003
        sv = np.array([[cx - sw/2, y_s, cz - sh/2], [cx + sw/2, y_s, cz - sh/2], [cx + sw/2, y_s, cz + sh/2], [cx - sw/2, y_s, cz + sh/2]], dtype=np.float64)
        sf = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        suv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        visual_parts.append(dict(
            name="actioncam_lcd", mesh=trimesh.Trimesh(sv, sf, process=False), custom_uv=suv,
            base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.12, metallic=0.05, specular=0.88, color_map=str(lcd_tex),
        ))

    elif obj_name == "soda_can":
        R, H = spec["radius"], spec["height"]
        body_mesh = _build_cylinder_watertight(center, R, H, sections=44)
        body_mesh.export(str(out_obj))
        # Coral-teal brushed aluminum wrap body
        visual_parts.append(dict(
            name="can_body", mesh=body_mesh,
            base_color=(0.14, 0.62, 0.68, 1.0), roughness=0.22, metallic=0.82, specular=0.88, color_map=None,
        ))
        # Vibrant coral center band
        band = trimesh.creation.cylinder(radius=R + 0.00025, height=H * 0.36, sections=44)
        band.apply_translation([cx, cy, cz + 0.004])
        visual_parts.append(dict(
            name="can_stripe", mesh=band,
            base_color=(0.90, 0.34, 0.24, 1.0), roughness=0.24, metallic=0.76, specular=0.85, color_map=None,
        ))
        # Brushed silver aluminum top lid & pull tab
        lid = trimesh.creation.cylinder(radius=R * 0.87, height=0.003, sections=36)
        lid.apply_translation([cx, cy, cz + H / 2.0 - 0.001])
        visual_parts.append(dict(
            name="can_lid", mesh=lid,
            base_color=(0.80, 0.82, 0.85, 1.0), roughness=0.18, metallic=0.95, specular=0.95, color_map=None,
        ))

    elif obj_name == "wide_tablet":
        W, D, H = spec["dims"]
        body_mesh = build_rounded_slab_fn(center, spec["dims"], corner_r=spec["corner_r"], bevel_r=spec["bevel_r"], n_arc=10, subdivide=True)
        body_mesh.export(str(out_obj))
        visual_parts.append(dict(
            name="tablet_chassis", mesh=body_mesh,
            base_color=(0.54, 0.57, 0.62, 1.0), roughness=0.24, metallic=0.86, specular=0.85, color_map=None,
        ))
        tab_tex = _make_label_texture(tex_dir / "tablet_screen.png", (16, 22, 34), (48, 92, 168), "LEONIDA", "FIELD PAD")
        sw, sh = W - 0.011, H - 0.012
        y_s = cy - D / 2.0 - 0.0003
        sv = np.array([[cx - sw/2, y_s, cz - sh/2], [cx + sw/2, y_s, cz - sh/2], [cx + sw/2, y_s, cz + sh/2], [cx - sw/2, y_s, cz + sh/2]], dtype=np.float64)
        sf = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        suv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        visual_parts.append(dict(
            name="tablet_screen", mesh=trimesh.Trimesh(sv, sf, process=False), custom_uv=suv,
            base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.09, metallic=0.05, specular=0.92, color_map=str(tab_tex),
        ))
        # Brushed graphite rear plate (+Y face)
        y_b = cy + D / 2.0 + 0.00025
        bv = np.array([[cx - sw/2, y_b, cz - sh/2], [cx + sw/2, y_b, cz - sh/2], [cx + sw/2, y_b, cz + sh/2], [cx - sw/2, y_b, cz + sh/2]], dtype=np.float64)
        bf = np.array([[0, 3, 2], [0, 2, 1]], dtype=np.int64)
        visual_parts.append(dict(
            name="tablet_back", mesh=trimesh.Trimesh(bv, bf, process=False),
            base_color=(0.24, 0.27, 0.32, 1.0), roughness=0.34, metallic=0.72, specular=0.72, color_map=None,
        ))

    elif obj_name == "compact_tool":
        W, D, H = spec["dims"]
        body_mesh = build_rounded_slab_fn(center, spec["dims"], corner_r=spec["corner_r"], bevel_r=spec["bevel_r"], n_arc=10, subdivide=True)
        body_mesh.export(str(out_obj))
        # High-visibility industrial orange anodized chassis
        visual_parts.append(dict(
            name="tool_body", mesh=body_mesh,
            base_color=(0.86, 0.36, 0.08, 1.0), roughness=0.38, metallic=0.22, specular=0.58, color_map=None,
        ))
        # Dark charcoal rubberized bumper band around middle
        bumper = build_rounded_slab_fn((cx, cy, cz - 0.006), (W + 0.0012, D + 0.0012, H * 0.34), corner_r=0.007, bevel_r=0.002, n_arc=8, subdivide=False)
        visual_parts.append(dict(
            name="tool_bumper", mesh=bumper,
            base_color=(0.10, 0.11, 0.13, 1.0), roughness=0.75, metallic=0.05, specular=0.28, color_map=None,
        ))
        # Metallic rotary dial on top (+Z)
        dial = trimesh.creation.cylinder(radius=0.011, height=0.009, sections=28)
        dial.apply_translation([cx + W * 0.16, cy, cz + H / 2.0 + 0.004])
        visual_parts.append(dict(
            name="tool_dial", mesh=dial,
            base_color=(0.26, 0.28, 0.32, 1.0), roughness=0.25, metallic=0.88, specular=0.85, color_map=None,
        ))
    else:
        raise ValueError(f"Unknown counterfactual object: {obj_name}")

    info = dict(
        object_name=obj_name,
        display_name=spec["display_name"],
        dim_label=spec["dim_label"],
        split=spec["split"],
        out_obj=str(out_obj),
        center_cm=[round(x * 100.0, 2) for x in center],
        vertices=int(len(body_mesh.vertices)),
        faces=int(len(body_mesh.faces)),
        is_watertight=bool(body_mesh.is_watertight),
        is_volume=bool(body_mesh.is_volume),
        euler_number=int(body_mesh.euler_number),
        volume_cm3=round(float(body_mesh.volume * 1e6), 2),
        extents_cm=[round(float(x * 100.0), 2) for x in body_mesh.extents],
        visual_subparts=len(visual_parts),
    )
    return body_mesh, visual_parts, info


# =============================================================================
# 2. Stage-C Force-Closure Exact-SDF Optimization (Antipodal & Tripod Wrap)
# =============================================================================

def optimize_counterfactual_stage_c(
    fit_before: dict[str, np.ndarray],
    target_j55: np.ndarray,
    mask_j55: np.ndarray,
    obj_world_T: np.ndarray,
    obj_mesh: trimesh.Trimesh,
    grasp_mode: str,
    gender: str,
    rage_metacarpal_mode: bool,
    load_smplx_fn,
    load_topology_fn,
    R_W_FROM_S_NP: np.ndarray,
    RIGHT_J21_SPEC,
    exact_mesh_sdf_fn,
    find_pad_clusters_fn,
    steps_p1: int = 140,
    steps_p2: int = 120,
    contact_margin_m: float = 0.0010,
    pen_margin_m: float = 0.0008,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stage-C exact-SDF zero-penetration + CoM force-closure refinement for any watertight CAD object."""
    t0 = time.perf_counter()
    model = load_smplx_fn(gender)
    topo = load_topology_fn()
    R_ws = torch.as_tensor(R_W_FROM_S_NP, dtype=torch.float32)

    T = len(fit_before["vertices_m"])
    V_obj = np.asarray(obj_mesh.vertices, dtype=np.float64)
    F_obj = np.asarray(obj_mesh.faces, dtype=np.int64)
    com_loc = np.asarray(obj_mesh.center_mass, dtype=np.float32)

    R_obj_t = torch.as_tensor(obj_world_T[:, :3, :3], dtype=torch.float32)
    t_obj_t = torch.as_tensor(obj_world_T[:, :3, 3], dtype=torch.float32)
    com_w_t = torch.bmm(R_obj_t, torch.as_tensor(com_loc)[None, :, None].expand(T, -1, -1)).squeeze(-1) + t_obj_t
    obj_x_w = R_obj_t[:, :, 0]
    obj_y_w = R_obj_t[:, :, 1]

    r_hidx = topo["right_hand_idx"].astype(np.int64)
    r_tip_vids = [int(idx) for kind, idx in RIGHT_J21_SPEC if kind == "v"]
    with torch.no_grad():
        out0 = model()
        rest_v = (out0.vertices[0] @ R_ws.T).numpy()
        rest_j = (out0.joints[0, :55] @ R_ws.T).numpy()

    r_pad_clusters = find_pad_clusters_fn(rest_v, r_hidx, r_tip_vids, radius_m=0.011)
    r_v2l = {int(v): i for i, v in enumerate(r_hidx)}
    r_pad_loc = [[r_v2l[v] for v in cl] for cl in r_pad_clusters]

    palm_c_rest = rest_j[[21, 40, 43, 49, 46]].mean(0)
    palm_loc_idx = np.where(np.linalg.norm(rest_v[r_hidx] - palm_c_rest, axis=-1) < 0.042)[0].tolist()

    betas_fix = torch.as_tensor(fit_before["betas"], dtype=torch.float32)
    go_fix = torch.as_tensor(fit_before["global_orient"], dtype=torch.float32)
    transl_fix = torch.as_tensor(fit_before["transl_w"], dtype=torch.float32)
    bp_base = torch.as_tensor(fit_before["body_pose"].reshape(T, 21, 3), dtype=torch.float32)
    lhp_base = torch.as_tensor(fit_before["left_hand_pose_smplx"].reshape(T, 15, 3), dtype=torch.float32)
    rhp_base = torch.as_tensor(fit_before["right_hand_pose_smplx"].reshape(T, 15, 3), dtype=torch.float32)
    tgt_j = torch.as_tensor(target_j55, dtype=torch.float32)
    valid_all = mask_j55.all(axis=0)
    z3 = torch.zeros((T, 3), dtype=torch.float32)
    z10 = torch.zeros((T, 10), dtype=torch.float32)

    arm_indices = [15, 16, 17, 18, 19, 20]
    delta_arm = torch.nn.Parameter(torch.zeros((T, 6, 3), dtype=torch.float32))
    rhand_pose = torch.nn.Parameter(rhp_base.clone())
    arm_jids = [i for i in (16, 17, 18, 19, 20, 21) if valid_all[i]]
    pip_idx = [1, 4, 7, 10]
    dip_idx = [2, 5, 8, 11]
    is_tripod = (grasp_mode == "tripod_wrap")

    def _forward():
        bp = bp_base.clone()
        bp[:, arm_indices] = bp_base[:, arm_indices] + delta_arm
        out = model(
            betas=betas_fix[None].expand(T, -1),
            global_orient=go_fix,
            transl=z3, jaw_pose=z3, leye_pose=z3, reye_pose=z3,
            body_pose=bp.reshape(T, 63),
            left_hand_pose=lhp_base.reshape(T, 45),
            right_hand_pose=rhand_pose.reshape(T, 45),
            expression=z10,
        )
        v_w = out.vertices @ R_ws.T + transl_fix[:, None, :]
        j_w = out.joints[:, :55] @ R_ws.T + transl_fix[:, None, :]
        return v_w, j_w, bp

    def _run_phase(n_steps, lr_hand, lr_arm, w_pen_q, w_pen_l, w_contact, w_fc, w_joint, w_arm_l2):
        opt = torch.optim.Adam([
            {"params": [rhand_pose], "lr": lr_hand},
            {"params": [delta_arm], "lr": lr_arm},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_hand * 0.06)
        for _ in range(n_steps):
            opt.zero_grad()
            v_w, j_w, _ = _forward()
            v_r = v_w[:, r_hidx, :]
            sdf_r = exact_mesh_sdf_fn(v_r, R_obj_t, t_obj_t, V_obj, F_obj)

            # 1) Strict zero penetration across all 778 right-hand MANO vertices (sum + per-frame worst-vertex penalty!)
            pen_r = torch.relu(pen_margin_m - sdf_r)
            loss_pen = (
                pen_r.pow(2).sum(dim=-1).mean() * w_pen_q
                + pen_r.pow(2).max(dim=-1).values.mean() * (w_pen_q * 4.0)
                + pen_r.sum(dim=-1).mean() * w_pen_l
            )

            # 2) Tight <1.5mm seating on all 5 fingertip pads
            pad_sdfs = torch.stack([sdf_r[:, cl].min(dim=-1).values for cl in r_pad_loc], dim=-1)
            gap_r = torch.relu(pad_sdfs - contact_margin_m)
            loss_contact = (gap_r.pow(2) * 3500.0 + gap_r * 80.0).mean() * w_contact

            # 3) Unified Palm Cradle Seating (thenar/palm braces +X edge while thumb & 4 fingers oppose across Y!)
            palm_s = sdf_r[:, palm_loc_idx].min(dim=-1).values
            palm_gap = torch.relu(palm_s - 0.0018)
            loss_palm = palm_gap.pow(2).mean() * 1800.0

            # 4) Unified 3-Way Force-Closure CoM Enclosure (Thumb -Y + 4-Fingers +Y + Palm +X cradle)
            ptips = torch.stack([v_r[:, cl, :].mean(dim=1) for cl in r_pad_loc], dim=1)
            p_th = ptips[:, 0]
            p_f4 = ptips[:, 1:].mean(dim=1)
            p_palm = v_r[:, palm_loc_idx, :].mean(dim=1)
            u_th = (p_th - com_w_t) / ((p_th - com_w_t).norm(dim=-1, keepdim=True) + 1e-6)
            u_f4 = (p_f4 - com_w_t) / ((p_f4 - com_w_t).norm(dim=-1, keepdim=True) + 1e-6)
            u_pm = (p_palm - com_w_t) / ((p_palm - com_w_t).norm(dim=-1, keepdim=True) + 1e-6)
            ty = ((p_th - com_w_t) * obj_y_w).sum(dim=-1)
            f4y = ((ptips[:, 1:] - com_w_t[:, None, :]) * obj_y_w[:, None, :]).sum(dim=-1)
            loss_fc = (
                (u_th + u_f4 + u_pm).pow(2).sum(dim=-1).mean() * 4.5
                + ((p_th + p_f4 + p_palm) / 3.0 - com_w_t).pow(2).sum(dim=-1).mean() * 520.0
                + (torch.relu(ty + 0.006).pow(2).mean() + torch.relu(0.004 - f4y).pow(2).mean()) * 900.0
            ) * w_fc

            # 5) Arm fidelity + anatomical limits + temporal smoothness
            loss_joint = (j_w[:, arm_jids] - tgt_j[:, arm_jids]).pow(2).mean() * w_joint
            loss_arm = (
                delta_arm.pow(2).mean() * w_arm_l2
                + torch.relu(delta_arm.abs() - (0.80 if is_tripod else 0.62)).pow(2).mean() * 85.0
            )
            loss_anat = (
                torch.relu(rhand_pose.abs() - 1.62).pow(2).mean() * 50.0
                + (rhand_pose - rhp_base).pow(2).mean() * 0.010
            )
            if rage_metacarpal_mode:
                loss_anat = loss_anat + (rhand_pose[:, dip_idx] - 0.60 * rhand_pose[:, pip_idx].detach()).pow(2).mean() * 0.12
            loss_smooth = torch.tensor(0.0)
            if T >= 2:
                loss_smooth = loss_smooth + (
                    (rhand_pose[1:] - rhand_pose[:-1]).pow(2).mean()
                    + (delta_arm[1:] - delta_arm[:-1]).pow(2).mean() * 2.5
                ) * 3.0
            if T >= 3:
                loss_smooth = loss_smooth + (
                    (rhand_pose[2:] - 2 * rhand_pose[1:-1] + rhand_pose[:-2]).pow(2).mean()
                    + (delta_arm[2:] - 2 * delta_arm[1:-1] + delta_arm[:-2]).pow(2).mean() * 3.0
                ) * 4.5

            loss = loss_pen + loss_contact + loss_palm + loss_fc + loss_joint + loss_arm + loss_anat + loss_smooth
            loss.backward()
            opt.step()
            sched.step()

    _run_phase(steps_p1, 0.058, 0.020, 1.8e4, 34.0, 20.0, 1.0, 110.0, 4.5)
    _run_phase(steps_p2, 0.018, 0.006, 1.1e5, 210.0, 24.0, 0.70, 100.0, 4.5)

    with torch.no_grad():
        v_w, j_w, bp_final = _forward()
        fit_after = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in fit_before.items()}
        fit_after["vertices_m"] = v_w.numpy().astype(np.float32)
        fit_after["joints_55_m"] = j_w.numpy().astype(np.float32)
        fit_after["body_pose"] = bp_final.numpy().reshape(T, 63).astype(np.float32)
        fit_after["right_hand_pose_smplx"] = rhand_pose.detach().numpy().reshape(T, 45).astype(np.float32)
        fit_after["right_hand_pose_mano"] = fit_after["right_hand_pose_smplx"].copy()

    return fit_after, dict(
        grasp_mode=grasp_mode,
        steps_p1=steps_p1,
        steps_p2=steps_p2,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


# =============================================================================
# 3. Exact 6D Ferrari-Canny Force-Closure Margin & SAPIEN 3.0.3 Free-Dynamics
# =============================================================================

FINGER_CHAINS = [
    [(1, 2, 0.010, False), (2, 3, 0.0085, False), (3, 4, 0.0070, True)],      # Thumb
    [(5, 6, 0.0085, False), (6, 7, 0.0075, False), (7, 8, 0.0065, True)],     # Index
    [(9, 10, 0.0085, False), (10, 11, 0.0075, False), (11, 12, 0.0065, True)],  # Middle
    [(13, 14, 0.0080, False), (14, 15, 0.0070, False), (15, 16, 0.0062, True)],  # Ring
    [(17, 18, 0.0072, False), (18, 19, 0.0065, False), (19, 20, 0.0058, True)],  # Pinky
]
PALM_SEGS = [
    (0, 1, 0.011), (0, 5, 0.010), (0, 9, 0.010), (0, 13, 0.0095), (0, 17, 0.0095),
    (5, 9, 0.0095), (9, 13, 0.0095), (13, 17, 0.009),
]


def extract_right_j21(verts: np.ndarray, j55: np.ndarray, RIGHT_J21_SPEC) -> np.ndarray:
    return np.asarray([j55[idx] if kind == "j" else verts[idx] for kind, idx in RIGHT_J21_SPEC], dtype=np.float64)


def build_anatomical_contact_regions(rest_v: np.ndarray, rest_j: np.ndarray, r_hidx: np.ndarray, r_pad_loc: list[list[int]]) -> list[list[int]]:
    """Build 10 distinct right-hand anatomical contact regions (5 distal pads + 4 medial phalanges + palm)."""
    hv = rest_v[r_hidx]
    regions = [list(cl) for cl in r_pad_loc]
    # 4 middle/proximal finger pad regions around PIP joints (41, 44, 50, 47)
    for jid in (41, 44, 50, 47):
        d = np.linalg.norm(hv - rest_j[jid], axis=-1)
        sel = np.where(d < 0.018)[0].tolist()
        if sel:
            regions.append(sel)
    # Palm / thenar cradle region
    palm_c = rest_j[[21, 40, 43, 49, 46]].mean(0)
    d_p = np.linalg.norm(hv - palm_c, axis=-1)
    p_sel = np.where(d_p < 0.042)[0].tolist()
    if p_sel:
        regions.append(p_sel)
    return regions


def compute_ferrari_canny_epsilon(
    verts_r_loc: np.ndarray,
    contact_regions: list[list[int]],
    V_obj: np.ndarray,
    F_obj: np.ndarray,
    com_loc: np.ndarray,
    obj_rad: float,
    mu: float = 0.75,
    contact_thresh_m: float = 0.006,
    n_cone_edges: int = 8,
) -> tuple[float, int]:
    """Exact 6D Ferrari-Canny L-infinity grasp quality margin epsilon (largest inscribed 6D wrench ball)."""
    s_all, _, c_all, n_all = igl.signed_distance(verts_r_loc, V_obj, F_obj, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
    pts, in_nrms = [], []
    for reg in contact_regions:
        sr = s_all[reg]
        # Valid non-deeply-penetrating contact within contact_thresh_m
        valid = np.where((sr >= -0.0015) & (sr <= contact_thresh_m))[0]
        if len(valid) > 0:
            best = reg[valid[np.argmin(np.abs(sr[valid]))]]
            n_out = n_all[best]
            nn = float(np.linalg.norm(n_out))
            if nn > 1e-6:
                pts.append(c_all[best])
                in_nrms.append(-n_out / nn)
    if len(pts) < 2:
        return 0.0, len(pts)

    wrenches = []
    angles = np.linspace(0.0, 2.0 * math.pi, n_cone_edges, endpoint=False)
    for p, n in zip(pts, in_nrms):
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n, ref)
        t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(n, t1)
        r = (p - com_loc) / max(obj_rad, 1e-6)
        for a in angles:
            f = (n + mu * (math.cos(a) * t1 + math.sin(a) * t2)) / math.sqrt(1.0 + mu * mu)
            wrenches.append(np.concatenate([f, np.cross(r, f)]))
    W = np.asarray(wrenches, dtype=np.float64)
    if len(W) < 8 or np.linalg.matrix_rank(W) < 6:
        return 0.0, len(pts)
    try:
        hull = ConvexHull(W, qhull_options="QJ")
        eps = float((-hull.equations[:, -1]).min())
        return max(0.0, eps), len(pts)
    except Exception:
        return 0.0, len(pts)


def _build_intrinsic_cage_capsules(j21: np.ndarray, pinch_stroke_m: float = 0.008):
    """Build skin-flush finger & palm capsules with purely intrinsic hand-centric cage closure (ZERO object info)."""
    p_thumb = j21[4]
    p_4mean = j21[[8, 12, 16, 20]].mean(0)
    p_palm = j21[[0, 5, 9, 13, 17]].mean(0)
    c_hand = 0.38 * p_thumb + 0.38 * p_4mean + 0.24 * p_palm

    caps_init, caps_tgt = [], []
    for chain in FINGER_CHAINS:
        for si, (i0, i1, rad, is_tip) in enumerate(chain):
            p0, p1 = j21[i0].copy(), j21[i1].copy()
            d = p1 - p0
            L = float(np.linalg.norm(d))
            if is_tip and L > rad + 1e-4:
                p1 = p1 - (d / L) * rad
            caps_init.append((p0, p1, rad))
            scale = 1.0 if si == 2 else (0.55 if si == 1 else 0.25)
            mid = 0.5 * (p0 + p1)
            rad_in = c_hand - mid
            shift = (rad_in / max(float(np.linalg.norm(rad_in)), 1e-9)) * (pinch_stroke_m * scale)
            caps_tgt.append((p0 + shift, p1 + shift, rad))
    for i0, i1, rad in PALM_SEGS:
        p0, p1 = j21[i0].copy(), j21[i1].copy()
        caps_init.append((p0, p1, rad))
        mid = 0.5 * (p0 + p1)
        rad_in = c_hand - mid
        shift = (rad_in / max(float(np.linalg.norm(rad_in)), 1e-9)) * 0.0025
        caps_tgt.append((p0 + shift, p1 + shift, rad))
    return caps_init, caps_tgt


def _cap_pose_and_hlen(p0: np.ndarray, p1: np.ndarray) -> tuple[sapien.Pose, float]:
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return sapien.Pose(mid, [1.0, 0.0, 0.0, 0.0]), 1e-4
    x = d / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return sapien.Pose(mid, [q[3], q[0], q[1], q[2]]), max(1e-4, 0.5 * L)


def run_sapien_free_dynamics_rollout(
    obj_mesh_path: Path,
    obj_mesh: trimesh.Trimesh,
    obj_T: np.ndarray,
    j21: np.ndarray,
    mass_kg: float = 0.15,
    mu: float = 0.6,
    duration_s: float = 1.0,
    hz: int = 240,
) -> dict[str, Any]:
    """Run a single 240 Hz SAPIEN 3.0.3 PhysX Free-Dynamics rollout under -9.81 m/s^2 gravity."""
    scene = sapien.Scene()
    scene.set_timestep(1.0 / hz)
    mat_o = sapien.physx.PhysxMaterial(static_friction=mu, dynamic_friction=mu, restitution=0.01)
    mat_h = sapien.physx.PhysxMaterial(static_friction=mu, dynamic_friction=mu, restitution=0.01)

    Ro = obj_T[:3, :3].astype(np.float64)
    to = obj_T[:3, 3].astype(np.float64)
    qo = Rotation.from_matrix(Ro).as_quat()
    ob = scene.create_actor_builder()
    ob.add_convex_collision_from_file(str(obj_mesh_path), material=mat_o)
    ob.set_initial_pose(sapien.Pose(to, [qo[3], qo[0], qo[1], qo[2]]))
    obj_a = ob.build(name="grasped_obj")
    od = obj_a.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)

    cm_loc = np.asarray(obj_mesh.center_mass, dtype=np.float64)
    I_scaled = np.asarray(obj_mesh.moment_inertia, dtype=np.float64) * (mass_kg / max(float(obj_mesh.mass), 1e-9))
    ev, evec = np.linalg.eigh(I_scaled)
    if np.linalg.det(evec) < 0:
        evec[:, 0] *= -1.0
    qi = Rotation.from_matrix(evec).as_quat()
    od.set_mass(float(mass_kg))
    od.set_cmass_local_pose(sapien.Pose(cm_loc, [qi[3], qi[0], qi[1], qi[2]]))
    od.set_inertia(np.maximum(ev, 1e-6))
    od.set_linear_damping(0.02)
    od.set_angular_damping(0.05)
    od.set_solver_velocity_iterations(16)
    for sh in od.get_collision_shapes():
        sh.set_collision_groups([1, 1, 0, 0])

    caps_init, caps_tgt = _build_intrinsic_cage_capsules(j21, pinch_stroke_m=0.008)
    hands = []
    for si, ((p0, p1, rad), (g0, g1, _)) in enumerate(zip(caps_init, caps_tgt)):
        pi, hl = _cap_pose_and_hlen(p0, p1)
        pg, _ = _cap_pose_and_hlen(g0, g1)
        hb = scene.create_actor_builder()
        hb.add_capsule_collision(radius=rad, half_length=hl, material=mat_h)
        hb.set_initial_pose(pi)
        ha = hb.build(name=f"hand_{si}")
        hd = ha.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        hd.set_disable_gravity(True)
        hd.set_mass(0.08)
        hd.set_inertia([8e-5, 8e-5, 8e-5])
        hd.set_linear_damping(0.0)
        hd.set_angular_damping(0.0)
        hd.set_solver_velocity_iterations(16)
        for sh in hd.get_collision_shapes():
            sh.set_collision_groups([1, 1, 2, 0])  # Hands ignore self-collision, collide with object
        hands.append((ha, hd, pi, pg))

    dt = 1.0 / hz
    m_h = 0.08
    kp_p, kd_p, f_max = 1800.0, 26.0, 14.0
    decay_p = math.exp(-(kd_p / m_h) * dt)
    kp_r, kd_r, tau_max = 2.0, 0.028, 0.50
    decay_r = math.exp(-(kd_r / 8e-5) * dt)

    def _quat_rotvec_err(q_tgt_wxyz: np.ndarray, q_cur_wxyz: np.ndarray) -> np.ndarray:
        """Fast exact closed-form axis-angle rotation error from q_cur to q_tgt (w, x, y, z)."""
        w1, x1, y1, z1 = float(q_tgt_wxyz[0]), float(q_tgt_wxyz[1]), float(q_tgt_wxyz[2]), float(q_tgt_wxyz[3])
        w2, x2, y2, z2 = float(q_cur_wxyz[0]), -float(q_cur_wxyz[1]), -float(q_cur_wxyz[2]), -float(q_cur_wxyz[3])
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        if qw < 0.0:
            qw, qx, qy, qz = -qw, -qx, -qy, -qz
        sn = math.sqrt(qx * qx + qy * qy + qz * qz)
        if sn < 1e-9:
            return np.zeros(3, dtype=np.float64)
        ang = 2.0 * math.atan2(sn, min(1.0, qw))
        s = ang / sn
        return np.array([qx * s, qy * s, qz * s], dtype=np.float64)

    # Pre-cache numpy pose arrays for zero-overhead 240 Hz stepping
    hand_arrays = [(ha, hd, np.asarray(pi.p, dtype=np.float64), np.asarray(pg.p, dtype=np.float64), np.asarray(pg.q, dtype=np.float64)) for ha, hd, pi, pg in hands]

    def _step_pd(ramp_val: float):
        inv_m = dt / m_h
        inv_I = dt / 8e-5
        for ha, hd, p_i, p_g, q_g in hand_arrays:
            cur = ha.get_pose()
            tgt_p = p_g if ramp_val >= 1.0 else ((1.0 - ramp_val) * p_i + ramp_val * p_g)
            f_s = kp_p * (tgt_p - cur.p)
            fn = math.sqrt(float(f_s[0] * f_s[0] + f_s[1] * f_s[1] + f_s[2] * f_s[2]))
            if fn > f_max:
                f_s = f_s * (f_max / fn)
            hd.set_linear_velocity(hd.get_linear_velocity() * decay_p + f_s * inv_m)
            ts = kp_r * _quat_rotvec_err(q_g, cur.q)
            tn = math.sqrt(float(ts[0] * ts[0] + ts[1] * ts[1] + ts[2] * ts[2]))
            if tn > tau_max:
                ts = ts * (tau_max / tn)
            hd.set_angular_velocity(hd.get_angular_velocity() * decay_r + ts * inv_I)

    # 18-step (75 ms) compliant pre-grasp engagement before full -9.81 m/s^2 gravity release
    od.set_disable_gravity(True)
    for s in range(18):
        _step_pd((s + 1) / 18.0)
        scene.step()

    # Release full -9.81 m/s^2 gravity for duration_s
    od.set_disable_gravity(False)
    com0_w = Ro @ cm_loc + to
    R0 = Ro.copy()
    n_steps = int(round(duration_s * hz))
    sample_stride = max(1, hz // 20)  # 20 Hz trajectory recording (21 points: 0.00..1.00 s)
    curve_t_s = [0.0]
    op0 = obj_a.get_pose()
    Rc0 = Rotation.from_quat([op0.q[1], op0.q[2], op0.q[3], op0.q[0]]).as_matrix()
    curve_disp_mm = [round(float(np.linalg.norm(Rc0 @ cm_loc + np.asarray(op0.p) - com0_w) * 1000.0), 2)]
    curve_rot_deg = [round(float(np.degrees(np.linalg.norm(Rotation.from_matrix(Rc0 @ R0.T).as_rotvec()))), 2)]

    disp_05_mm, rot_05_deg = 0.0, 0.0
    disp_mm, rot_deg = 0.0, 0.0
    com_w = com0_w.copy()
    for step in range(n_steps):
        _step_pd(1.0)
        scene.step()
        op = obj_a.get_pose()
        Rc = Rotation.from_quat([op.q[1], op.q[2], op.q[3], op.q[0]]).as_matrix()
        com_w = Rc @ cm_loc + np.asarray(op.p)
        disp_mm = float(np.linalg.norm(com_w - com0_w) * 1000.0)
        rot_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(Rc @ R0.T).as_rotvec())))
        if step == int(0.5 * hz) - 1:
            disp_05_mm, rot_05_deg = disp_mm, rot_deg
        if (step + 1) % sample_stride == 0 or step == n_steps - 1:
            curve_t_s.append(round((step + 1) / hz, 3))
            curve_disp_mm.append(round(disp_mm, 2))
            curve_rot_deg.append(round(rot_deg, 2))

    dropped = bool((disp_mm > 50.0) or (com_w[2] < com0_w[2] - 0.05))
    return dict(
        disp_05_mm=round(disp_05_mm, 2),
        disp_10_mm=round(disp_mm, 2),
        rot_05_deg=round(rot_05_deg, 2),
        rot_10_deg=round(rot_deg, 2),
        dropped=dropped,
        curve_t_s=curve_t_s,
        curve_disp_mm=curve_disp_mm,
        curve_rot_deg=curve_rot_deg,
    )


# =============================================================================
# 4. Exact Z-Buffered 2D Contact-Region Rasterization & Coarse OBB Supervision
# =============================================================================

def compute_coarse_obb_distance_m(pts_loc: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, inflate_m: float = 0.015) -> np.ndarray:
    """Compute unsigned SE(3) coarse OBB surface distance matching ENGINE_FINE_HOI_SPEC.md baseline.

    Note: Interior points (including deep interpenetration!) clamp to 0.0 m, and the +15 mm coarse
    registration margin + box corners ignore curved/chamfered surface geometry.
    """
    mn = bmin - inflate_m
    mx = bmax + inflate_m
    q = np.clip(pts_loc, mn[None, :], mx[None, :])
    return np.linalg.norm(pts_loc - q, axis=-1)


def rasterize_2d_contact_map(
    verts_world: np.ndarray,
    faces: np.ndarray,
    vert_contact_val: np.ndarray,
    cam: dict[str, Any],
    sem_mask: np.ndarray,
) -> np.ndarray:
    """Fast exact Z-buffered 2D contact projection onto (H, W) float32 in [0, 1] using calibrated K, R, t."""
    H, W = int(cam["height"]), int(cam["width"])
    pts_c = verts_world.astype(np.float64) @ cam["R"].T + cam["t"]
    z = pts_c[:, 2]
    uv_h = pts_c @ cam["K"].T
    u = uv_h[:, 0] / np.maximum(uv_h[:, 2], 1e-6)
    v = uv_h[:, 1] / np.maximum(uv_h[:, 2], 1e-6)

    # Sort triangles back-to-front (painter's algorithm using face centroid Z) for clean occlusion handling
    fz = z[faces].mean(axis=1)
    fval = vert_contact_val[faces].max(axis=1)
    valid_f = (z[faces].min(axis=1) > 0.03)
    order = np.argsort(-fz)  # far to near

    canvas = np.zeros((H, W), dtype=np.uint8)
    for fi in order:
        if not valid_f[fi]:
            continue
        tri_idx = faces[fi]
        pts2d = np.stack([u[tri_idx], v[tri_idx]], axis=-1)
        if np.any(pts2d[:, 0] < -20) or np.any(pts2d[:, 0] > W + 20) or np.any(pts2d[:, 1] < -20) or np.any(pts2d[:, 1] > H + 20):
            continue
        poly = np.rint(pts2d).astype(np.int32)
        val_u8 = int(np.clip(round(float(fval[fi]) * 255.0), 0, 255))
        cv2.fillConvexPoly(canvas, poly, val_u8)

    # Restrict strictly to visible right-hand (2) or object (9) foreground pixels from SAPIEN raytracing!
    fg = (sem_mask == 2) | (sem_mask == 9)
    out = (canvas.astype(np.float32) / 255.0) * fg.astype(np.float32)
    return out


# Multi-view spherical camera templates around the grasped object (azimuth_deg, elev_deg, radius_m)
EXP5_CAM_VIEWS = [
    ("v0_front_thumb",  -28.0,  10.0, 0.36),
    ("v1_front_obliq",   34.0,  16.0, 0.37),
    ("v2_rear_fingers", 152.0,  12.0, 0.36),
    ("v3_rear_obliq",  -146.0,  18.0, 0.37),
    ("v4_lateral_pos",   88.0,   8.0, 0.38),
    ("v5_top_obliq",    -65.0,  42.0, 0.38),
]


def _make_object_orbit_cam(
    obj_world_T: np.ndarray,
    center_loc: np.ndarray,
    az_deg: float,
    el_deg: float,
    rad_m: float,
    hfov_deg: float,
    res: int,
    world_to_camera_fn,
    name: str,
) -> dict[str, Any]:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    # In object local frame: -Y is front screen, +Y is rear backplate, +Z is up
    ray_loc = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)], dtype=np.float64)
    eye_loc = center_loc + rad_m * ray_loc
    R_o = obj_world_T[:3, :3].astype(np.float64)
    t_o = obj_world_T[:3, 3].astype(np.float64)
    eye = R_o @ eye_loc + t_o
    aim = R_o @ center_loc + t_o
    R = world_to_camera_fn(eye, aim, roll_deg=0.0)
    t = -R @ eye
    f = (res / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    K = np.array([[f, 0.0, (res - 1.0) / 2.0], [0.0, f, (res - 1.0) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return dict(name=name, K=K, R=R, t=t, eye=eye, aim=aim, near_m=0.02, far_m=30.0, width=res, height=res)


# =============================================================================
# 5. Stage Entrypoints: init, worker, aggregate
# =============================================================================

def stage_init(args: argparse.Namespace) -> None:
    """Compute and cache the shared ep03 Stage A+B Raw IK trajectory once for all 5 counterfactual workers."""
    sys.path.insert(0, str(args.bridge_dir.resolve()))
    sys.path.insert(0, str((args.bridge_dir / "sapien_hoi_physics").resolve()))
    sys.path.insert(0, str(args.handrender_root.resolve()))

    from retarget_gta6_to_smplx import _map_bone_dicts_to_smplx55, _norm_key, canonicalize_to_handrender_world, retarget_to_smplx
    from sapien_hoi_physics import _load_hoi_rig_subset

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "ep03_base_ik_cache.npz"
    ep3_rig = _load_hoi_rig_subset(
        args.assets_dir / "ep03_phone_grasp_selfie_duo_hoi_rig.npz",
        "0x27FF07A669B198F4",
        _map_bone_dicts_to_smplx55, _norm_key, canonicalize_to_handrender_world,
    )
    t0 = time.perf_counter()
    fit_bef, _ = retarget_to_smplx(
        ep3_rig["canon_j55"], ep3_rig["mask_j55"], gender=args.gender,
        steps_body=150, steps_hands=150,
        rage_metacarpal_mode=(ep3_rig["parse_meta"]["finger_rig_mode"] == "rage_metacarpal_base"),
    )
    ik_s = round(time.perf_counter() - t0, 2)
    np.savez_compressed(
        cache_path,
        canon_j55=ep3_rig["canon_j55"],
        mask_j55=ep3_rig["mask_j55"],
        obj_world_T=ep3_rig["obj_world_T"],
        valid_frame_indices=np.asarray(ep3_rig["valid_frame_indices"], dtype=np.int32),
        rage_metacarpal_mode=np.asarray([ep3_rig["parse_meta"]["finger_rig_mode"] == "rage_metacarpal_base"]),
        **{f"bef_{k}": v for k, v in fit_bef.items()},
    )
    print(f"[INIT] Cached ep03 Raw IK (22 frames) in {ik_s}s -> {cache_path}", flush=True)


def stage_worker(args: argparse.Namespace) -> None:
    """Run full counterfactual optimization + PhysX Free-Dynamics + Showcase + Exp 5 export for ONE object."""
    t_start = time.perf_counter()
    obj_name = args.object
    spec = OBJECT_SPECS[obj_name]

    sys.path.insert(0, str(args.bridge_dir.resolve()))
    sys.path.insert(0, str((args.bridge_dir / "sapien_hoi_physics").resolve()))
    sys.path.insert(0, str(args.handrender_root.resolve()))

    from common_sapien import (
        StandaloneSapienRenderer,
        build_smplx_anatomical_parts,
        smooth_vertex_normals,
        tonemap_agx_batch,
        world_to_camera_opencv,
    )
    from smplx_body_motion import LEFT_J21_SPEC, RIGHT_J21_SPEC, R_W_FROM_S_NP, load_smplx, load_topology
    from intercross_motion import _closed_topology
    from sapien_hoi_physics import (
        _build_rounded_slab,
        _find_fingertip_pad_clusters,
        _make_contact_colormap_texture,
        _populate_hoi_scene,
        build_parametric_cad_smartphone,
        evaluate_hoi_physics,
        exact_mesh_sdf,
    )

    topo = load_topology()
    model = load_smplx(args.gender)
    R_ws = torch.as_tensor(R_W_FROM_S_NP, dtype=torch.float32)
    r_hidx = topo["right_hand_idx"].astype(np.int64)
    r_tip_vids = [int(idx) for kind, idx in RIGHT_J21_SPEC if kind == "v"]
    full_faces = topo["faces"].astype(np.int64)
    r_hand_faces_mask = topo["right_hand_faces"].astype(bool)
    r_hand_faces = full_faces[r_hand_faces_mask]

    with torch.no_grad():
        out0 = model()
        rest_v = (out0.vertices[0] @ R_ws.T).numpy()
        rest_j = (out0.joints[0, :55] @ R_ws.T).numpy()
    r_pad_clusters = _find_fingertip_pad_clusters(rest_v, r_hidx, r_tip_vids, radius_m=0.011)
    r_v2l = {int(v): i for i, v in enumerate(r_hidx)}
    r_pad_loc = [[r_v2l[v] for v in cl] for cl in r_pad_clusters]
    contact_regions = build_anatomical_contact_regions(rest_v, rest_j, r_hidx, r_pad_loc)

    # Load cached ep03 Raw IK
    cache = np.load(args.out_dir / "ep03_base_ik_cache.npz", allow_pickle=False)
    canon_j55 = cache["canon_j55"]
    mask_j55 = cache["mask_j55"]
    obj_world_T = cache["obj_world_T"]
    rage_mode = bool(cache["rage_metacarpal_mode"][0])
    fit_bef = {k[4:]: cache[k] for k in cache.files if k.startswith("bef_")}
    T = len(canon_j55)

    obj_out_dir = args.out_dir / "objects" / obj_name
    mesh_dir = obj_out_dir / "meshes"
    tex_dir = obj_out_dir / "textures"
    obj_out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build watertight CAD object
    print(f"[{obj_name}] 1/5 Building watertight parametric CAD object...", flush=True)
    obj_mesh, visual_parts, mesh_info = build_counterfactual_cad_object(
        obj_name, mesh_dir, tex_dir, _build_rounded_slab, build_parametric_cad_smartphone
    )
    obj_mesh_path = Path(mesh_info["out_obj"])
    V_obj = np.asarray(obj_mesh.vertices, dtype=np.float64)
    F_obj = np.asarray(obj_mesh.faces, dtype=np.int64)
    com_loc = np.asarray(obj_mesh.center_mass, dtype=np.float64)
    obj_rad = float(np.linalg.norm(V_obj - com_loc, axis=-1).max())
    obj_bmin, obj_bmax = V_obj.min(0), V_obj.max(0)

    # 2) Stage-C exact-SDF + Force-Closure Re-Optimization (all 22 frames)
    print(f"[{obj_name}] 2/5 Running Stage-C Exact-SDF Force-Closure optimization (22 frames)...", flush=True)
    fit_aft, opt_info = optimize_counterfactual_stage_c(
        fit_bef, canon_j55, mask_j55, obj_world_T, obj_mesh,
        grasp_mode=spec["grasp_mode"], gender=args.gender, rage_metacarpal_mode=rage_mode,
        load_smplx_fn=load_smplx, load_topology_fn=load_topology,
        R_W_FROM_S_NP=R_W_FROM_S_NP, RIGHT_J21_SPEC=RIGHT_J21_SPEC,
        exact_mesh_sdf_fn=exact_mesh_sdf, find_pad_clusters_fn=_find_fingertip_pad_clusters,
        steps_p1=150, steps_p2=160,
    )

    # 3) Quantitative Static Contact QA + Exact Ferrari-Canny Force-Closure (all 22 frames)
    print(f"[{obj_name}] 3/5 Evaluating Static Contact QA + 6D Ferrari-Canny Force-Closure...", flush=True)
    act_L = [False] * T
    act_R = [True] * T
    qa_bef, hmap_bef = evaluate_hoi_physics(
        fit_bef, canon_j55, mask_j55, obj_world_T, obj_mesh, act_L, act_R,
        load_topology, _closed_topology, LEFT_J21_SPEC, RIGHT_J21_SPEC,
    )
    qa_aft, hmap_aft = evaluate_hoi_physics(
        fit_aft, canon_j55, mask_j55, obj_world_T, obj_mesh, act_L, act_R,
        load_topology, _closed_topology, LEFT_J21_SPEC, RIGHT_J21_SPEC,
    )

    fc_stats = {}
    for mu_fc in (0.6, 0.9):
        fc_b, fc_a = [], []
        for t in range(T):
            Ro, to = obj_world_T[t, :3, :3].astype(np.float64), obj_world_T[t, :3, 3].astype(np.float64)
            vb_loc = (fit_bef["vertices_m"][t, r_hidx].astype(np.float64) - to) @ Ro
            va_loc = (fit_aft["vertices_m"][t, r_hidx].astype(np.float64) - to) @ Ro
            eb, _ = compute_ferrari_canny_epsilon(vb_loc, contact_regions, V_obj, F_obj, com_loc, obj_rad, mu=mu_fc)
            ea, _ = compute_ferrari_canny_epsilon(va_loc, contact_regions, V_obj, F_obj, com_loc, obj_rad, mu=mu_fc)
            fc_b.append(eb)
            fc_a.append(ea)
        fc_stats[f"mu_{mu_fc:.1f}"] = dict(
            before_mean=round(float(np.mean(fc_b)), 4),
            before_fc_rate_pct=round(float(100.0 * np.mean([x > 1e-4 for x in fc_b])), 1),
            after_mean=round(float(np.mean(fc_a)), 4),
            after_fc_rate_pct=round(float(100.0 * np.mean([x > 1e-4 for x in fc_a])), 1),
        )

    # 4) SAPIEN 3.0.3 PhysX Free-Dynamics Gravity Verification (11 frames x 4 (mass, mu) regimes = 88 rollouts!)
    print(f"[{obj_name}] 4/5 Running SAPIEN 3.0.3 PhysX 240Hz Free-Dynamics Gravity Tests (88 rollouts)...", flush=True)
    eval_frames = list(range(0, T, 2))  # 11 frames spanning entire ep03 trajectory
    regimes = [(0.15, 0.6), (0.15, 0.9), (0.30, 0.6), (0.30, 0.9)]
    dyn_results: dict[str, Any] = {"eval_frames": eval_frames, "regimes": {}}

    all_b_d05, all_b_d10, all_b_rot05, all_b_rot10, all_b_drop = [], [], [], [], []
    all_a_d05, all_a_d10, all_a_rot05, all_a_rot10, all_a_drop = [], [], [], [], []
    all_b_curves, all_a_curves = [], []
    curve_t_ref = None

    for mass_kg, mu_val in regimes:
        rkey = f"m{mass_kg:.2f}_mu{mu_val:.1f}"
        rb_list, ra_list = [], []
        for t in eval_frames:
            j21_b = extract_right_j21(fit_bef["vertices_m"][t], fit_bef["joints_55_m"][t], RIGHT_J21_SPEC)
            j21_a = extract_right_j21(fit_aft["vertices_m"][t], fit_aft["joints_55_m"][t], RIGHT_J21_SPEC)
            rb = run_sapien_free_dynamics_rollout(obj_mesh_path, obj_mesh, obj_world_T[t], j21_b, mass_kg=mass_kg, mu=mu_val)
            ra = run_sapien_free_dynamics_rollout(obj_mesh_path, obj_mesh, obj_world_T[t], j21_a, mass_kg=mass_kg, mu=mu_val)
            rb_list.append(rb)
            ra_list.append(ra)
            curve_t_ref = ra["curve_t_s"]

        def _agg(lst):
            return dict(
                disp_05_mm_mean=round(float(np.mean([x["disp_05_mm"] for x in lst])), 2),
                disp_10_mm_mean=round(float(np.mean([x["disp_10_mm"] for x in lst])), 2),
                disp_10_mm_median=round(float(np.median([x["disp_10_mm"] for x in lst])), 2),
                rot_05_deg_mean=round(float(np.mean([x["rot_05_deg"] for x in lst])), 2),
                rot_10_deg_mean=round(float(np.mean([x["rot_10_deg"] for x in lst])), 2),
                drop_rate_pct=round(float(100.0 * np.mean([x["dropped"] for x in lst])), 1),
                mean_curve_disp_mm=[round(float(v), 2) for v in np.mean([x["curve_disp_mm"] for x in lst], axis=0)],
                median_curve_disp_mm=[round(float(v), 2) for v in np.median([x["curve_disp_mm"] for x in lst], axis=0)],
            )

        dyn_results["regimes"][rkey] = dict(
            mass_kg=mass_kg, mu=mu_val, before=_agg(rb_list), after=_agg(ra_list)
        )
        all_b_d05.extend([x["disp_05_mm"] for x in rb_list])
        all_b_d10.extend([x["disp_10_mm"] for x in rb_list])
        all_b_rot05.extend([x["rot_05_deg"] for x in rb_list])
        all_b_rot10.extend([x["rot_10_deg"] for x in rb_list])
        all_b_drop.extend([x["dropped"] for x in rb_list])
        all_b_curves.extend([x["curve_disp_mm"] for x in rb_list])

        all_a_d05.extend([x["disp_05_mm"] for x in ra_list])
        all_a_d10.extend([x["disp_10_mm"] for x in ra_list])
        all_a_rot05.extend([x["rot_05_deg"] for x in ra_list])
        all_a_rot10.extend([x["rot_10_deg"] for x in ra_list])
        all_a_drop.extend([x["dropped"] for x in ra_list])
        all_a_curves.extend([x["curve_disp_mm"] for x in ra_list])

    dyn_results["overall"] = dict(
        curve_t_s=curve_t_ref,
        before=dict(
            disp_05_mm_mean=round(float(np.mean(all_b_d05)), 2),
            disp_10_mm_mean=round(float(np.mean(all_b_d10)), 2),
            rot_05_deg_mean=round(float(np.mean(all_b_rot05)), 2),
            rot_10_deg_mean=round(float(np.mean(all_b_rot10)), 2),
            drop_rate_pct=round(float(100.0 * np.mean(all_b_drop)), 1),
            mean_curve_disp_mm=[round(float(v), 2) for v in np.mean(all_b_curves, axis=0)],
            p25_curve_disp_mm=[round(float(v), 2) for v in np.percentile(all_b_curves, 25, axis=0)],
            p75_curve_disp_mm=[round(float(v), 2) for v in np.percentile(all_b_curves, 75, axis=0)],
        ),
        after=dict(
            disp_05_mm_mean=round(float(np.mean(all_a_d05)), 2),
            disp_10_mm_mean=round(float(np.mean(all_a_d10)), 2),
            rot_05_deg_mean=round(float(np.mean(all_a_rot05)), 2),
            rot_10_deg_mean=round(float(np.mean(all_a_rot10)), 2),
            drop_rate_pct=round(float(100.0 * np.mean(all_a_drop)), 1),
            mean_curve_disp_mm=[round(float(v), 2) for v in np.mean(all_a_curves, axis=0)],
            p25_curve_disp_mm=[round(float(v), 2) for v in np.percentile(all_a_curves, 25, axis=0)],
            p75_curve_disp_mm=[round(float(v), 2) for v in np.percentile(all_a_curves, 75, axis=0)],
        ),
    )

    print(
        f"[{obj_name}] QA: max_pen {qa_bef['right_hand']['max_pen_depth_mm']}->{qa_aft['right_hand']['max_pen_depth_mm']}mm | "
        f"gap {qa_bef['right_hand']['fingertip_gap_mean_mm']}->{qa_aft['right_hand']['fingertip_gap_mean_mm']}mm | "
        f"FC(0.6) {fc_stats['mu_0.6']['before_mean']}->{fc_stats['mu_0.6']['after_mean']} | "
        f"PhysX d1.0s {dyn_results['overall']['before']['disp_10_mm_mean']}->{dyn_results['overall']['after']['disp_10_mm_mean']}mm | "
        f"drop {dyn_results['overall']['before']['drop_rate_pct']}%->{dyn_results['overall']['after']['drop_rate_pct']}%",
        flush=True,
    )

    # 5) SAPIEN 3.0.3 Vulkan RT Showcase Renders (448x448, 32spp) + Exp 5 Multi-View Dataset Export (256x256, 16spp)
    print(f"[{obj_name}] 5/5 Rendering SAPIEN 3.0.3 Vulkan RT Showcase (3 HDRIs) & Exporting Exp 5 Multi-View Dataset...", flush=True)
    cmap_png = _make_contact_colormap_texture(tex_dir / "sdf_contact_colormap.png")
    hero_t = 10
    torso_z_hero = float(fit_aft["joints_55_m"][hero_t, 9, 2])
    cam_hero_front = _make_object_orbit_cam(obj_world_T[hero_t], com_loc, -32.0, 12.0, 0.34, 42.0, 448, world_to_camera_opencv, "hero_front")
    cam_hero_rear = _make_object_orbit_cam(obj_world_T[hero_t], com_loc, 148.0, 14.0, 0.34, 42.0, 448, world_to_camera_opencv, "hero_rear")

    ren_hi = StandaloneSapienRenderer(width=448, height=448, spp=32, bounces=5, cache_dir=obj_out_dir / ".cache_hi")
    showcase_dir = obj_out_dir / "showcase"
    showcase_dir.mkdir(parents=True, exist_ok=True)
    max_cam_err = 0.0

    for hname, hfile in HDRI_FILES.items():
        hpath = args.hdri_dir / hfile
        ren_hi.set_hdri(hpath, strength=1.0)
        jobs = [
            ("after_front", fit_aft, hmap_aft, cam_hero_front, False),
            ("after_rear", fit_aft, hmap_aft, cam_hero_rear, False),
            ("before_hmap_rear", fit_bef, hmap_bef, cam_hero_rear, True),
            ("after_hmap_rear", fit_aft, hmap_aft, cam_hero_rear, True),
        ]
        hdrs, gains = [], []
        for jname, st, hm, cam, is_hm in jobs:
            _populate_hoi_scene(
                ren_hi, st["vertices_m"][hero_t], torso_z_hero, args.gender,
                obj_world_T[hero_t], visual_parts, build_smplx_anatomical_parts, smooth_vertex_normals, topo,
                heatmap_mode=is_hm, cmap_png=cmap_png,
                sdf_L_m=hm["sdf_L_m"][hero_t], sdf_R_m=hm["sdf_R_m"][hero_t],
                obj_sdf_mesh=obj_mesh, obj_sdf_m=hm["obj_sdf_m"][hero_t],
            )
            hdr, sem, err = ren_hi.render_camera(cam)
            max_cam_err = max(max_cam_err, err)
            hdrs.append(hdr)
            fg = sem > 0
            luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
            med = float(np.percentile(luma[fg], 58)) if fg.any() else 0.25
            target_ev = 0.22 if hname == "neon_night" else 0.27
            gains.append(float(np.clip(target_ev / max(med, 1e-4), 0.05, 64.0)))
        rgbs = tonemap_agx_batch(hdrs, gains, look="AgX - Medium High Contrast")
        for (jname, *_), rgb in zip(jobs, rgbs):
            Image.fromarray(rgb).save(showcase_dir / f"{hname}_{jname}.png")
    del ren_hi

    # Export Exp 5 Multi-View Dataset Shards if --exp5-dataset-dir is provided
    exp5_counts = {}
    if args.exp5_dataset_dir is not None:
        exp5_res = 256
        ren_lo = StandaloneSapienRenderer(width=exp5_res, height=exp5_res, spp=16, bounces=4, cache_dir=obj_out_dir / ".cache_lo")
        ds_obj_dir = args.exp5_dataset_dir / obj_name
        (ds_obj_dir / "images").mkdir(parents=True, exist_ok=True)
        (ds_obj_dir / "labels").mkdir(parents=True, exist_ok=True)

        # Build exact render plan per object split (strictly disjoint train vs held-out unseen test!)
        render_specs = []
        if spec["split"] == "train":
            train_frames = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 19, 21]  # 16 frames
            val_frames = [4, 8, 12, 16, 18, 20]  # 6 in-domain val frames
            # Daylight HDRI: BOTH Raw IK (Groups A/B) and Stage-C (Groups C/D)
            for pose_tag, st, hm in [("raw_ik", fit_bef, hmap_bef), ("stage_c", fit_aft, hmap_aft)]:
                render_specs.append((f"train_{pose_tag}", "midday", pose_tag, st, hm, train_frames, EXP5_CAM_VIEWS))
            render_specs.append(("val_indomain_stage_c", "midday", "stage_c", fit_aft, hmap_aft, val_frames, EXP5_CAM_VIEWS[:4]))
        else:
            # Unseen Test Objects (`soda_can`, `compact_tool`): ONLY unseen lighting (`sunset` & `neon_night`)!
            test_frames = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 21]  # 12 frames
            probe_frames = [0, 4, 8, 12, 16, 20]  # 6 frames for Raw-IK penetration stress-test probe
            for hname in ("sunset", "neon_night"):
                render_specs.append((f"test_{hname}_stage_c", hname, "stage_c", fit_aft, hmap_aft, test_frames, EXP5_CAM_VIEWS))
                render_specs.append((f"penprobe_{hname}_raw_ik", hname, "raw_ik", fit_bef, hmap_bef, probe_frames, EXP5_CAM_VIEWS[:4]))

        manifest_rows = []
        rng = np.random.default_rng(abs(hash(obj_name)) % (2**31))
        for subset_name, hname, pose_tag, st, hm, flist, cam_list in render_specs:
            hpath = args.hdri_dir / HDRI_FILES[hname]
            ren_lo.set_hdri(hpath, strength=1.0)
            hdr_batch, gain_batch, meta_batch = [], [], []
            for t in flist:
                Ro = obj_world_T[t, :3, :3].astype(np.float64)
                to = obj_world_T[t, :3, 3].astype(np.float64)
                vr_w = st["vertices_m"][t, r_hidx].astype(np.float64)
                vr_loc = (vr_w - to) @ Ro
                v_all_w = st["vertices_m"][t].astype(np.float64)

                # 1) Exact Watertight Mesh SDF on all 778 right-hand MANO vertices (in meters)
                sdf_exact = hm["sdf_R_m"][t].astype(np.float32)  # signed meters
                # 2) Coarse OBB unsigned distance (meters) matching ENGINE_FINE_HOI_SPEC.md baseline
                d_obb = compute_coarse_obb_distance_m(vr_loc, obj_bmin, obj_bmax, inflate_m=0.015).astype(np.float32)
                # 3) Coarse 0.24m sphere fallback proximity (for Group A baseline audit)
                d_sphere = np.linalg.norm(vr_loc - com_loc[None, :], axis=-1).astype(np.float32)

                # Per-fingertip exact non-neg distance (mm) and coarse OBB distance (mm)
                tip_exact_mm = np.array([max(0.0, float(sdf_exact[cl].min())) * 1000.0 for cl in r_pad_loc], dtype=np.float32)
                tip_raw_signed_mm = np.array([float(sdf_exact[cl].min()) * 1000.0 for cl in r_pad_loc], dtype=np.float32)
                tip_obb_mm = np.array([float(d_obb[cl].min()) * 1000.0 for cl in r_pad_loc], dtype=np.float32)

                # Exact & OBB binary vertex contact masks (778,)
                # Exact zero-penetration surface contact: 0 <= sdf <= 5mm (Stage-C GT)
                c3d_exact_clean = ((sdf_exact >= -0.0005) & (sdf_exact <= 0.005)).astype(np.float32)
                # Naive Mesh+RawIK label (sdf <= 5mm, treats penetration as contact!)
                c3d_mesh_naive = (sdf_exact <= 0.005).astype(np.float32)
                # Coarse OBB pseudo-contact (d_obb <= 20mm per ENGINE_FINE_HOI_SPEC.md)
                c3d_obb = (d_obb <= 0.020).astype(np.float32)
                # Coarse OBB + 0.24m sphere baseline (Group A: coarse OBB <= 25mm or within 0.08m sphere shell)
                c3d_obb_raw = ((d_obb <= 0.025) | (d_sphere <= 0.065)).astype(np.float32)
                # Penetration ground-truth mask (truly penetrating vertices: sdf < -1.0 mm)
                pen_mask_3d = (sdf_exact < -0.001).astype(np.float32)

                # Populate SAPIEN scene once per frame, render all cameras for this frame!
                torso_z = float(st["joints_55_m"][t, 9, 2])
                _populate_hoi_scene(
                    ren_lo, st["vertices_m"][t], torso_z, args.gender,
                    obj_world_T[t], visual_parts, build_smplx_anatomical_parts, smooth_vertex_normals, topo,
                    heatmap_mode=False,
                )

                # Build full-body vertex contact arrays (10475,) for fast 2D rasterization
                v_c_exact = np.zeros(len(v_all_w), dtype=np.float32); v_c_exact[r_hidx] = c3d_exact_clean
                v_c_naive = np.zeros(len(v_all_w), dtype=np.float32); v_c_naive[r_hidx] = c3d_mesh_naive
                v_c_obb = np.zeros(len(v_all_w), dtype=np.float32); v_c_obb[r_hidx] = c3d_obb
                v_c_obb_raw = np.zeros(len(v_all_w), dtype=np.float32); v_c_obb_raw[r_hidx] = c3d_obb_raw

                # Also project object-surface contact for crisp 2D contact regions on BOTH hand & object
                o_sdf = hm["obj_sdf_m"][t].astype(np.float32)
                V_obj_w = (V_obj @ Ro.T + to).astype(np.float64)
                o_c_exact = ((o_sdf >= -0.0005) & (o_sdf <= 0.005)).astype(np.float32)
                o_c_naive = (o_sdf <= 0.005).astype(np.float32)
                o_c_obb = (o_sdf <= 0.020).astype(np.float32)
                o_c_obb_raw = (o_sdf <= 0.028).astype(np.float32)

                for cname, az, el, rad in cam_list:
                    # Slight natural camera jitter (+/-3 deg, +/-1.5 cm)
                    az_j = az + float(rng.uniform(-3.0, 3.0))
                    el_j = el + float(rng.uniform(-2.5, 2.5))
                    rad_j = rad + float(rng.uniform(-0.015, 0.015))
                    cam = _make_object_orbit_cam(
                        obj_world_T[t], com_loc, az_j, el_j, rad_j, 44.0, exp5_res, world_to_camera_opencv, cname
                    )
                    hdr, sem, err = ren_lo.render_camera(cam)
                    max_cam_err = max(max_cam_err, err)
                    fg = sem > 0
                    luma = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]
                    med = float(np.percentile(luma[fg], 58)) if fg.any() else 0.25
                    target_ev = 0.22 if hname == "neon_night" else 0.27
                    gain = float(np.clip(target_ev / max(med, 1e-4), 0.05, 64.0))

                    # Exact Z-buffered 2D contact masks (union of hand + object visible contact surfaces)
                    m2d_exact = np.maximum(
                        rasterize_2d_contact_map(v_all_w, r_hand_faces, v_c_exact, cam, sem),
                        rasterize_2d_contact_map(V_obj_w, F_obj, o_c_exact, cam, sem),
                    )
                    m2d_naive = np.maximum(
                        rasterize_2d_contact_map(v_all_w, r_hand_faces, v_c_naive, cam, sem),
                        rasterize_2d_contact_map(V_obj_w, F_obj, o_c_naive, cam, sem),
                    )
                    m2d_obb = np.maximum(
                        rasterize_2d_contact_map(v_all_w, r_hand_faces, v_c_obb, cam, sem),
                        rasterize_2d_contact_map(V_obj_w, F_obj, o_c_obb, cam, sem),
                    )
                    m2d_obb_raw = np.maximum(
                        rasterize_2d_contact_map(v_all_w, r_hand_faces, v_c_obb_raw, cam, sem),
                        rasterize_2d_contact_map(V_obj_w, F_obj, o_c_obb_raw, cam, sem),
                    )

                    sid = f"{obj_name}_{subset_name}_f{t:02d}_{cname}"
                    lbl_path = ds_obj_dir / "labels" / f"{sid}.npz"
                    np.savez_compressed(
                        lbl_path,
                        sdf_exact_m=sdf_exact,
                        c3d_exact_clean=c3d_exact_clean,
                        c3d_mesh_naive=c3d_mesh_naive,
                        c3d_obb=c3d_obb,
                        c3d_obb_raw=c3d_obb_raw,
                        pen_mask_3d=pen_mask_3d,
                        tip_exact_mm=tip_exact_mm,
                        tip_raw_signed_mm=tip_raw_signed_mm,
                        tip_obb_mm=tip_obb_mm,
                        m2d_exact=(m2d_exact > 0.5).astype(np.uint8),
                        m2d_naive=(m2d_naive > 0.5).astype(np.uint8),
                        m2d_obb=(m2d_obb > 0.5).astype(np.uint8),
                        m2d_obb_raw=(m2d_obb_raw > 0.5).astype(np.uint8),
                        fg_mask=((sem == 2) | (sem == 9)).astype(np.uint8),
                    )
                    hdr_batch.append(hdr)
                    gain_batch.append(gain)
                    meta_batch.append(dict(
                        id=sid,
                        object=obj_name,
                        split=spec["split"],
                        subset=subset_name,
                        lighting=hname,
                        pose_tag=pose_tag,
                        frame_idx=int(t),
                        camera=cname,
                        image_rel=f"{obj_name}/images/{sid}.png",
                        label_rel=f"{obj_name}/labels/{sid}.npz",
                        n_pen_verts=int(pen_mask_3d.sum()),
                        n_exact_contact_verts=int(c3d_exact_clean.sum()),
                    ))

            rgbs_batch = tonemap_agx_batch(hdr_batch, gain_batch, look="AgX - Medium High Contrast")
            for mrow, rgb in zip(meta_batch, rgbs_batch):
                Image.fromarray(rgb).save(args.exp5_dataset_dir / mrow["image_rel"])
                manifest_rows.append(mrow)
            exp5_counts[subset_name] = len(meta_batch)

        (ds_obj_dir / "manifest.jsonl").write_text(
            "\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8"
        )
        del ren_lo

    # Save object worker metrics JSON
    worker_report = dict(
        object_name=obj_name,
        display_name=spec["display_name"],
        dim_label=spec["dim_label"],
        split=spec["split"],
        grasp_mode=spec["grasp_mode"],
        mesh_info=mesh_info,
        stage_c_opt=opt_info,
        static_qa=dict(before=qa_bef["right_hand"], after=qa_aft["right_hand"]),
        joint_fidelity=dict(
            before_wrists_mm=qa_bef["wrists_mpjpe_mm"],
            after_wrists_mm=qa_aft["wrists_mpjpe_mm"],
            before_upper_mm=qa_bef["upper_body_mpjpe_mm"],
            after_upper_mm=qa_aft["upper_body_mpjpe_mm"],
        ),
        ferrari_canny=fc_stats,
        free_dynamics_gravity=dyn_results,
        max_camera_reproj_err_px=round(max_cam_err, 6),
        exp5_exported_counts=exp5_counts,
        worker_elapsed_seconds=round(time.perf_counter() - t_start, 2),
    )
    (obj_out_dir / "worker_metrics.json").write_text(json.dumps(worker_report, indent=2), encoding="utf-8")
    print(f"[{obj_name}] DONE in {worker_report['worker_elapsed_seconds']}s!", flush=True)


def stage_aggregate(args: argparse.Namespace) -> None:
    """Aggregate all 5 counterfactual worker reports into a single verified metrics JSON & Exp 5 manifest."""
    obj_order = ["slim_smartphone", "thick_actioncam", "soda_can", "wide_tablet", "compact_tool"]
    per_obj = {}
    for nm in obj_order:
        p = args.out_dir / "objects" / nm / "worker_metrics.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing worker report: {p}")
        per_obj[nm] = json.loads(p.read_text(encoding="utf-8"))

    # Compute cross-object averages
    def _mean(fn):
        return round(float(np.mean([fn(per_obj[nm]) for nm in obj_order])), 2)

    summary = dict(
        schema="leonida4d_sapien_counterfactual_gravity_v1",
        objects_order=obj_order,
        num_objects=len(obj_order),
        num_hdris=3,
        physx_hz=240,
        gravity_m_s2=-9.81,
        rollout_duration_s=1.0,
        masses_kg=[0.15, 0.30],
        frictions_mu=[0.6, 0.9],
        total_physx_rollouts=len(obj_order) * 11 * 4 * 2,
        aggregate_means=dict(
            static_before=dict(
                max_pen_mm=_mean(lambda d: d["static_qa"]["before"]["max_pen_depth_mm"]),
                pen_vol_cm3=_mean(lambda d: d["static_qa"]["before"]["pen_volume_cm3_mean"]),
                tip_gap_mm=_mean(lambda d: d["static_qa"]["before"]["fingertip_gap_mean_mm"]),
                stable_contact_lt5mm_pct=_mean(lambda d: d["static_qa"]["before"]["contact_ratio_frames_lt5mm_pct"]),
                ferrari_canny_mu06=round(float(np.mean([per_obj[n]["ferrari_canny"]["mu_0.6"]["before_mean"] for n in obj_order])), 4),
                ferrari_canny_mu09=round(float(np.mean([per_obj[n]["ferrari_canny"]["mu_0.9"]["before_mean"] for n in obj_order])), 4),
            ),
            static_after=dict(
                max_pen_mm=_mean(lambda d: d["static_qa"]["after"]["max_pen_depth_mm"]),
                pen_vol_cm3=_mean(lambda d: d["static_qa"]["after"]["pen_volume_cm3_mean"]),
                tip_gap_mm=_mean(lambda d: d["static_qa"]["after"]["fingertip_gap_mean_mm"]),
                stable_contact_lt5mm_pct=_mean(lambda d: d["static_qa"]["after"]["contact_ratio_frames_lt5mm_pct"]),
                ferrari_canny_mu06=round(float(np.mean([per_obj[n]["ferrari_canny"]["mu_0.6"]["after_mean"] for n in obj_order])), 4),
                ferrari_canny_mu09=round(float(np.mean([per_obj[n]["ferrari_canny"]["mu_0.9"]["after_mean"] for n in obj_order])), 4),
            ),
            gravity_before=dict(
                disp_05_mm=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["before"]["disp_05_mm_mean"]),
                disp_10_mm=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["before"]["disp_10_mm_mean"]),
                rot_10_deg=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["before"]["rot_10_deg_mean"]),
                drop_rate_pct=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["before"]["drop_rate_pct"]),
            ),
            gravity_after=dict(
                disp_05_mm=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["after"]["disp_05_mm_mean"]),
                disp_10_mm=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["after"]["disp_10_mm_mean"]),
                rot_10_deg=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["after"]["rot_10_deg_mean"]),
                drop_rate_pct=_mean(lambda d: d["free_dynamics_gravity"]["overall"]["after"]["drop_rate_pct"]),
            ),
        ),
        per_object=per_obj,
    )
    out_json = args.out_dir / "counterfactual_gravity_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[AGGREGATE] Wrote {out_json}", flush=True)

    # Merge Exp 5 dataset manifests if present
    if args.exp5_dataset_dir is not None and args.exp5_dataset_dir.is_dir():
        all_rows = []
        for nm in obj_order:
            mp = args.exp5_dataset_dir / nm / "manifest.jsonl"
            if mp.is_file():
                all_rows.extend([ln for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()])
        merged_m = args.exp5_dataset_dir / "manifest_all.jsonl"
        merged_m.write_text("\n".join(all_rows) + "\n", encoding="utf-8")
        print(f"[AGGREGATE] Merged {len(all_rows)} Exp 5 samples -> {merged_m}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("init", "worker", "aggregate"), required=True)
    parser.add_argument("--object", choices=list(OBJECT_SPECS.keys()), default="slim_smartphone")
    parser.add_argument("--bridge-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--handrender-root", type=Path, default=Path("./third_party/handrender"))
    parser.add_argument("--assets-dir", type=Path, default=Path("./data/leonida4d/hoi_object_assets"))
    parser.add_argument("--hdri-dir", type=Path, default=Path("./data/leonida4d/hdris"))
    parser.add_argument("--out-dir", type=Path, default=Path("./out/sapien_counterfactual"))
    parser.add_argument("--exp5-dataset-dir", type=Path, default=None)
    parser.add_argument("--gender", choices=("neutral", "male", "female"), default="neutral")
    args = parser.parse_args()

    if args.stage == "init":
        stage_init(args)
    elif args.stage == "worker":
        stage_worker(args)
    elif args.stage == "aggregate":
        stage_aggregate(args)


if __name__ == "__main__":
    main()
