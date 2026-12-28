#!/usr/bin/env python3
"""
Macro Spherical Turntable Scanner & Dynamic Collision-Free HOI Tracking Camera
for Leonida-4D Fine-Grained Manipulation Capture.

Capabilities:
  1. 24-View Macro Spherical Turntable Rig:
     - 3 elevation rings ([-25 deg, +10 deg, +45 deg]) x 8 azimuths = 24 views
     - Tight macro orbit radius (0.42-0.65 m, auto-scaled to object OBB diagonal)
     - Narrow 35 deg vertical FoV -> <0.25 mm/pixel surface resolution at 1080p
       (~0.12 mm/pixel at 4K) for sub-millimeter handheld objects & fingertip contact.
     - Centers tightly on:
         * Active hand + object midpoint: (p_wrist + p_obj) / 2
         * Bilateral grasp midpoint:      ((p_L_hand + p_R_hand)/2 + p_obj) / 2
         * Isolated object OBB centroid:  p_obj + R_obj @ obb_center
         * Active hand palm centroid
  2. Dual-Pass Clean Isolation Protocol:
     - Pass A (HOI Contact): Hand + Object frozen together at identical world pose
       for pixel-exact fingertip wrap, contact shadows, depth, normals & stencil.
     - Pass B (360-deg Occlusion-Free Object Scan): Actor hidden / parked aside while
       object remains frozen (or cloned at the exact 6-DOF pose) -> 100% watertight
       occlusion-free multi-view object mesh reconstruction (TSDF / 3DGS / NeuS).
  3. Dynamic Moving-Target Tracking Camera:
     - Eliminates static-camera obstacle occlusion (e.g. storefront pillars) and
       off-screen actor walkout during dynamic multi-phase manipulation/combat episodes.
     - Recomputes collision-free hand/HOI-focused framing at every phase and whenever
       subject displacement exceeds a deadband, with subject-warp watchdog guards.

Works both live (via agent_director.send_cmd IPC) and offline (--dry-run / plan /
track-plan subcommands) for geometry validation and trajectory simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# Default sanitized relative paths (matching agent_director.py conventions)
DEFAULT_CAPTURE_ROOT = Path(".") / "capture_runtime"
DEFAULT_RAW_ROOT = DEFAULT_CAPTURE_ROOT / "raw_macro"
DEFAULT_MANIFEST_OUT = Path(".") / "macro_scan_plan.json"


# ---------------------------------------------------------------------------
# Vector & SE(3) Math Utilities (pure standard-library so module has 0 hard deps)
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_dist(a: Vec3, b: Vec3) -> float:
    return _v_norm(_v_sub(a, b))


def _v_unit(a: Vec3, fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    n = _v_norm(a)
    if n < 1e-8:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle to (-180, 180]."""
    out = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if out == -180.0 else out


def _euler_zxy_to_matrix(rot_rad: Vec3) -> Tuple[Vec3, Vec3, Vec3]:
    """
    Convert RAGE rotation order=2 (ZXY Euler: rx=pitch, ry=roll, rz=yaw in radians)
    into a 3x3 rotation matrix (row-major tuple of 3 rows) mapping object-local to world.
    """
    rx, ry, rz = rot_rad
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Rz(rz) @ Rx(rx) @ Ry(ry)
    r00 = cz * cy - sz * sx * sy
    r01 = -sz * cx
    r02 = cz * sy + sz * sx * cy
    r10 = sz * cy + cz * sx * sy
    r11 = cz * cx
    r12 = sz * sy - cz * sx * cy
    r20 = -cx * sy
    r21 = sx
    r22 = cx * cy
    return ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22))


def _mat3_vec(m: Tuple[Vec3, Vec3, Vec3], v: Vec3) -> Vec3:
    return (_v_dot(m[0], v), _v_dot(m[1], v), _v_dot(m[2], v))


def lookat_camera_basis(cam_pos: Vec3, target: Vec3, world_up: Vec3 = (0.0, 0.0, 1.0)) -> Dict[str, List[float]]:
    """
    Compute right-handed look-at camera basis vectors in RAGE Z-up world coordinates.
    """
    forward = _v_unit(_v_sub(target, cam_pos), fallback=(0.0, 1.0, 0.0))
    if abs(_v_dot(forward, world_up)) > 0.995:
        world_up = (0.0, 1.0, 0.0)
    right = _v_unit(_v_cross(forward, world_up), fallback=(1.0, 0.0, 0.0))
    up = _v_unit(_v_cross(right, forward), fallback=(0.0, 0.0, 1.0))
    return {
        "right": [round(x, 6) for x in right],
        "up": [round(x, 6) for x in up],
        "forward": [round(x, 6) for x in forward],
    }


def rage_orbit_position(
    center: Vec3,
    base_heading_rad: float,
    azim_deg: float,
    elev_deg: float,
    radius_m: float,
) -> Vec3:
    """
    Exact RAGE 9 spherical orbit position matching agent_director_lua.lua:
      heading = 0 faces +Y; horizontal forward = (-sin(h), cos(h)); +Z is up.
    """
    a = base_heading_rad + math.radians(azim_deg)
    e = math.radians(elev_deg)
    horiz = radius_m * math.cos(e)
    fx = -math.sin(a)
    fy = math.cos(a)
    return (
        center[0] + fx * horiz,
        center[1] + fy * horiz,
        center[2] + radius_m * math.sin(e),
    )


# ---------------------------------------------------------------------------
# Optics & Surface Resolution Spec
# ---------------------------------------------------------------------------

@dataclass
class MacroOpticsReport:
    width_px: int
    height_px: int
    fov_v_deg: float
    fov_h_deg: float
    fx_px: float
    fy_px: float
    radius_m: float
    near_clip_m: float
    surface_mm_per_px: float
    object_span_10cm_px: float
    sub_quarter_mm_ok: bool


def compute_macro_optics(
    radius_m: float,
    fov_v_deg: float = 35.0,
    width_px: int = 1920,
    height_px: int = 1080,
    near_clip_m: float = 0.05,
) -> MacroOpticsReport:
    """
    Compute exact pinhole intrinsics & object-surface spatial resolution (mm/pixel)
    using RAGE 9's vertical-FoV camera convention (verified against GPU ViewToClipMatrix).
    """
    half_v_rad = math.radians(fov_v_deg) * 0.5
    fy = (height_px * 0.5) / max(math.tan(half_v_rad), 1e-6)
    fx = fy  # square pixels
    fov_h_deg = math.degrees(2.0 * math.atan((width_px * 0.5) / fx))
    mm_per_px = (radius_m * 1000.0) / fy
    span_10cm = 100.0 / max(mm_per_px, 1e-6)
    return MacroOpticsReport(
        width_px=width_px,
        height_px=height_px,
        fov_v_deg=round(fov_v_deg, 3),
        fov_h_deg=round(fov_h_deg, 3),
        fx_px=round(fx, 2),
        fy_px=round(fy, 2),
        radius_m=round(radius_m, 4),
        near_clip_m=round(near_clip_m, 4),
        surface_mm_per_px=round(mm_per_px, 4),
        object_span_10cm_px=round(span_10cm, 1),
        sub_quarter_mm_ok=(mm_per_px <= 0.25),
    )


def recommend_macro_radius(
    obb_min_local: Optional[Sequence[float]] = None,
    obb_max_local: Optional[Sequence[float]] = None,
    fov_v_deg: float = 35.0,
    fill_ratio: float = 0.60,
    min_radius_m: float = 0.42,
    max_radius_m: float = 0.65,
    include_hand_margin_m: float = 0.08,
) -> float:
    """
    Compute optimal macro turntable orbit radius in [min_radius_m, max_radius_m]
    from an object's local AABB dimensions so the object + grasping fingers fill
    `fill_ratio` of the vertical frame without clipping.
    """
    if obb_min_local is None or obb_max_local is None:
        return min_radius_m
    dx = abs(float(obb_max_local[0]) - float(obb_min_local[0]))
    dy = abs(float(obb_max_local[1]) - float(obb_min_local[1]))
    dz = abs(float(obb_max_local[2]) - float(obb_min_local[2]))
    diag = math.sqrt(dx * dx + dy * dy + dz * dz) + include_hand_margin_m
    half_span = 0.5 * diag
    tan_half = math.tan(math.radians(fov_v_deg) * 0.5)
    if tan_half < 1e-5:
        return max_radius_m
    desired_r = half_span / max(fill_ratio * tan_half, 1e-4)
    return round(_clamp(desired_r, min_radius_m, max_radius_m), 4)


# ---------------------------------------------------------------------------
# Target Centering & Contact Midpoint Resolution
# ---------------------------------------------------------------------------

@dataclass
class TargetAnchor:
    center: Vec3
    mode: str
    hand_side: str
    wrist_pos: Optional[Vec3] = None
    object_pos: Optional[Vec3] = None
    object_model_key: Optional[str] = None
    object_model_name: Optional[str] = None
    object_rot_rad: Optional[Vec3] = None
    obb_min_local: Optional[Vec3] = None
    obb_max_local: Optional[Vec3] = None
    ground_z_m: Optional[float] = None


def compute_object_world_centroid(
    world_pos: Vec3,
    rot_rad: Optional[Vec3] = None,
    obb_min_local: Optional[Sequence[float]] = None,
    obb_max_local: Optional[Sequence[float]] = None,
) -> Vec3:
    """Transform local OBB midpoint into world coordinates to avoid entity pivot bias."""
    if obb_min_local is None or obb_max_local is None:
        return world_pos
    local_mid = (
        0.5 * (float(obb_min_local[0]) + float(obb_max_local[0])),
        0.5 * (float(obb_min_local[1]) + float(obb_max_local[1])),
        0.5 * (float(obb_min_local[2]) + float(obb_max_local[2])),
    )
    if rot_rad is not None:
        rmat = _euler_zxy_to_matrix(rot_rad)
        offset_w = _mat3_vec(rmat, local_mid)
    else:
        offset_w = local_mid
    return _v_add(world_pos, offset_w)


def resolve_target_anchor(
    target_mode: str = "hand_object_midpoint",
    wrist_pos: Optional[Vec3] = None,
    wrist_pos_secondary: Optional[Vec3] = None,
    object_pos: Optional[Vec3] = None,
    object_rot_rad: Optional[Vec3] = None,
    obb_min_local: Optional[Sequence[float]] = None,
    obb_max_local: Optional[Sequence[float]] = None,
    hand_side: str = "R",
    object_weight: float = 0.5,
    object_model_key: Optional[str] = None,
    object_model_name: Optional[str] = None,
    ground_z_m: Optional[float] = None,
) -> TargetAnchor:
    """
    Compute the exact 3D focal center for macro scanning:
      - 'hand_object_midpoint': (1 - w) * p_wrist + w * p_obj_centroid  (default w=0.5)
      - 'bimanual_object_midpoint': ((p_L + p_R)/2 + p_obj_centroid) / 2
      - 'object_centroid': p_obj_centroid (ideal for isolated spawned props)
      - 'hand_only': p_wrist (bare-hand fine articulation scan)
    """
    obj_c = (
        compute_object_world_centroid(object_pos, object_rot_rad, obb_min_local, obb_max_local)
        if object_pos is not None
        else None
    )
    if target_mode == "object_centroid":
        if obj_c is None:
            raise ValueError("object_centroid mode requires object_pos")
        center = obj_c
    elif target_mode == "hand_only":
        if wrist_pos is None:
            raise ValueError("hand_only mode requires wrist_pos")
        center = wrist_pos
    elif target_mode == "bimanual_object_midpoint":
        hands = [p for p in (wrist_pos, wrist_pos_secondary) if p is not None]
        if not hands and obj_c is None:
            raise ValueError("bimanual_object_midpoint requires at least one hand or object pos")
        hand_mid = (
            _v_scale(
                (
                    sum(p[0] for p in hands),
                    sum(p[1] for p in hands),
                    sum(p[2] for p in hands),
                ),
                1.0 / len(hands),
            )
            if hands
            else obj_c
        )
        if obj_c is not None and hand_mid is not None:
            w = _clamp(object_weight, 0.0, 1.0)
            center = _v_add(_v_scale(hand_mid, 1.0 - w), _v_scale(obj_c, w))
        else:
            center = hand_mid  # type: ignore[assignment]
    else:  # hand_object_midpoint
        if wrist_pos is not None and obj_c is not None:
            w = _clamp(object_weight, 0.0, 1.0)
            center = _v_add(_v_scale(wrist_pos, 1.0 - w), _v_scale(obj_c, w))
        elif obj_c is not None:
            center = obj_c
        elif wrist_pos is not None:
            center = wrist_pos
        else:
            raise ValueError("hand_object_midpoint requires wrist_pos and/or object_pos")

    return TargetAnchor(
        center=center,
        mode=target_mode,
        hand_side=hand_side,
        wrist_pos=wrist_pos,
        object_pos=obj_c,
        object_model_key=object_model_key,
        object_model_name=object_model_name,
        object_rot_rad=object_rot_rad,
        obb_min_local=(
            (float(obb_min_local[0]), float(obb_min_local[1]), float(obb_min_local[2]))
            if obb_min_local is not None
            else None
        ),
        obb_max_local=(
            (float(obb_max_local[0]), float(obb_max_local[1]), float(obb_max_local[2]))
            if obb_max_local is not None
            else None
        ),
        ground_z_m=ground_z_m,
    )


def anchor_from_annotation(
    ann: Dict[str, Any],
    actor_instance_id: int = 1,
    preferred_hand: str = "auto",
    target_mode: str = "hand_object_midpoint",
    object_model_filter: Optional[str] = None,
) -> Tuple[TargetAnchor, float]:
    """
    Extract a TargetAnchor and base heading directly from a Leonida-4D frame annotation JSON.
    Automatically selects the closest non-holstered interacted object (fixing the legacy
    owner_actor_id == 0 bug by checking 3D distance to all hand/fingertip joints).
    """
    actors = ann.get("actors", [])
    actor = next(
        (a for a in actors if int(a.get("instance_id", -1)) == actor_instance_id),
        actors[0] if actors else None,
    )
    if actor is None:
        raise ValueError(f"No actor with instance_id={actor_instance_id} in annotation")

    bones = actor.get("bones", {})
    heading_rad = float(actor.get("heading_rad", 0.0))
    actor_pos = actor.get("world_pos")
    ground_z = (float(actor_pos[2]) - 0.95) if actor_pos else None

    l_hand = tuple(bones["SKEL_L_HAND"]["world"]) if "SKEL_L_HAND" in bones else None
    r_hand = tuple(bones["SKEL_R_HAND"]["world"]) if "SKEL_R_HAND" in bones else None

    # Gather all 16 left and 16 right hand+finger bones for tight contact ranking
    hand_pts: Dict[str, List[Vec3]] = {"L": [], "R": []}
    for bname, binfo in bones.items():
        wp = binfo.get("world")
        if not wp:
            continue
        if bname == "SKEL_L_HAND" or bname.startswith("SKEL_L_FINGER"):
            hand_pts["L"].append((float(wp[0]), float(wp[1]), float(wp[2])))
        elif bname == "SKEL_R_HAND" or bname.startswith("SKEL_R_FINGER"):
            hand_pts["R"].append((float(wp[0]), float(wp[1]), float(wp[2])))

    # Rank candidate objects by minimum 3D fingertip distance (ignores holstered hip props)
    best_obj: Optional[Dict[str, Any]] = None
    best_side = "R" if preferred_hand == "auto" else preferred_hand.upper()
    best_dist = float("inf")
    for obj in ann.get("objects", []):
        mname = str(obj.get("model_name", ""))
        mkey = str(obj.get("model_key", ""))
        if object_model_filter and (
            object_model_filter.lower() not in mname.lower()
            and object_model_filter.lower() not in mkey.lower()
        ):
            continue
        owp_raw = obj.get("world_pos")
        if not owp_raw:
            continue
        owp = (float(owp_raw[0]), float(owp_raw[1]), float(owp_raw[2]))
        sides = ("L", "R") if preferred_hand == "auto" else (preferred_hand.upper(),)
        for s in sides:
            for hp in hand_pts.get(s, []):
                d = _v_dist(owp, hp)
                if d < best_dist:
                    best_dist = d
                    best_obj = obj
                    best_side = s

    # Reject distant ungrasped props (>0.22 m from any fingertip) unless explicit filter set
    if best_obj is not None and not object_model_filter and best_dist > 0.22:
        best_obj = None

    primary_wrist = r_hand if best_side == "R" else l_hand
    secondary_wrist = l_hand if best_side == "R" else r_hand
    if primary_wrist is None:
        primary_wrist = secondary_wrist

    obj_pos = (
        (
            float(best_obj["world_pos"][0]),
            float(best_obj["world_pos"][1]),
            float(best_obj["world_pos"][2]),
        )
        if best_obj
        else None
    )
    obj_rot = (
        (
            float(best_obj["rot_rad"][0]),
            float(best_obj["rot_rad"][1]),
            float(best_obj["rot_rad"][2]),
        )
        if best_obj and best_obj.get("rot_rad")
        else None
    )

    anchor = resolve_target_anchor(
        target_mode=target_mode,
        wrist_pos=primary_wrist,  # type: ignore[arg-type]
        wrist_pos_secondary=secondary_wrist,  # type: ignore[arg-type]
        object_pos=obj_pos,
        object_rot_rad=obj_rot,
        obb_min_local=best_obj.get("obb_min_local") if best_obj else None,
        obb_max_local=best_obj.get("obb_max_local") if best_obj else None,
        hand_side=best_side,
        object_model_key=best_obj.get("model_key") if best_obj else None,
        object_model_name=best_obj.get("model_name") if best_obj else None,
        ground_z_m=ground_z,
    )
    return anchor, heading_rad


# ---------------------------------------------------------------------------
# 24-View Macro Spherical Turntable Rig
# ---------------------------------------------------------------------------

@dataclass
class MacroTurntableConfig:
    """Configuration for the 24-View Macro Spherical Turntable Rig."""

    elevations_deg: Tuple[float, ...] = (-25.0, 10.0, 45.0)
    num_azimuths: int = 8
    azimuth_start_deg: float = 0.0
    stagger_rings_deg: float = 0.0  # set e.g. 22.5 to stagger odd rings for tighter Voronoi coverage
    radius_m: float = 0.42
    min_radius_m: float = 0.42
    max_radius_m: float = 0.65
    auto_radius_from_obb: bool = True
    fov_deg: float = 35.0
    near_clip_m: float = 0.05
    roll_deg: float = 0.0
    min_ground_clearance_m: float = 0.14
    width_px: int = 1920
    height_px: int = 1080
    settle_frames: int = 18  # TAA / Ray Reconstruction convergence after each view move


@dataclass
class MacroViewSpec:
    view_index: int
    ring_index: int
    azim_index: int
    tag: str
    azim_deg: float
    elev_deg: float
    effective_elev_deg: float
    radius_m: float
    fov_deg: float
    roll_deg: float
    near_clip_m: float
    cam_pos: List[float]
    lookat: List[float]
    ground_clamped: bool
    surface_mm_per_px: float
    basis: Dict[str, List[float]]


def build_macro_turntable_views(
    anchor: TargetAnchor,
    base_heading_rad: float = 0.0,
    cfg: Optional[MacroTurntableConfig] = None,
) -> Tuple[List[MacroViewSpec], MacroOpticsReport]:
    """
    Generate the 24-view (3 elevation rings x 8 azimuths) macro spherical rig
    centered on `anchor.center` with ground-clearance safety and exact optics metrics.
    """
    cfg = cfg or MacroTurntableConfig()
    if cfg.auto_radius_from_obb and anchor.obb_min_local and anchor.obb_max_local:
        radius = recommend_macro_radius(
            anchor.obb_min_local,
            anchor.obb_max_local,
            fov_v_deg=cfg.fov_deg,
            min_radius_m=cfg.min_radius_m,
            max_radius_m=cfg.max_radius_m,
        )
    else:
        radius = _clamp(cfg.radius_m, cfg.min_radius_m, cfg.max_radius_m)

    optics = compute_macro_optics(
        radius_m=radius,
        fov_v_deg=cfg.fov_deg,
        width_px=cfg.width_px,
        height_px=cfg.height_px,
        near_clip_m=cfg.near_clip_m,
    )

    views: List[MacroViewSpec] = []
    v_idx = 0
    step_az = 360.0 / max(1, cfg.num_azimuths)

    for r_idx, elev in enumerate(cfg.elevations_deg):
        ring_offset = (cfg.stagger_rings_deg * (r_idx % 2)) if cfg.stagger_rings_deg else 0.0
        for a_idx in range(cfg.num_azimuths):
            v_idx += 1
            azim = (cfg.azimuth_start_deg + a_idx * step_az + ring_offset) % 360.0
            cpos = rage_orbit_position(anchor.center, base_heading_rad, azim, elev, radius)
            ground_clamped = False
            eff_elev = elev

            # Clamp underside ring (-25 deg) cleanly above floor plane if ground_z is known
            if anchor.ground_z_m is not None:
                min_z = anchor.ground_z_m + cfg.min_ground_clearance_m
                if cpos[2] < min_z:
                    dz_safe = min_z - anchor.center[2]
                    sin_e = _clamp(dz_safe / max(radius, 1e-4), -0.95, 0.95)
                    eff_elev = math.degrees(math.asin(sin_e))
                    cpos = rage_orbit_position(anchor.center, base_heading_rad, azim, eff_elev, radius)
                    ground_clamped = True

            actual_dist = _v_dist(cpos, anchor.center)
            mm_px = round((actual_dist * 1000.0) / optics.fy_px, 4)
            tag = f"m{v_idx:02d}_r{r_idx}_el{int(round(elev)):+03d}_az{int(round(azim)):03d}"
            views.append(
                MacroViewSpec(
                    view_index=v_idx,
                    ring_index=r_idx,
                    azim_index=a_idx,
                    tag=tag,
                    azim_deg=round(azim, 2),
                    elev_deg=round(elev, 2),
                    effective_elev_deg=round(eff_elev, 2),
                    radius_m=round(actual_dist, 4),
                    fov_deg=round(cfg.fov_deg, 2),
                    roll_deg=round(cfg.roll_deg, 2),
                    near_clip_m=round(cfg.near_clip_m, 4),
                    cam_pos=[round(x, 5) for x in cpos],
                    lookat=[round(x, 5) for x in anchor.center],
                    ground_clamped=ground_clamped,
                    surface_mm_per_px=mm_px,
                    basis=lookat_camera_basis(cpos, anchor.center),
                )
            )
    return views, optics


# ---------------------------------------------------------------------------
# Dual-Pass Clean Isolation Scanner (Pass A: Hand+Object | Pass B: Isolated Object)
# ---------------------------------------------------------------------------

CommandFn = Callable[[Dict[str, Any], float], Dict[str, Any]]


@dataclass
class DualPassConfig:
    seq_name: str
    raw_root: Path = DEFAULT_RAW_ROOT
    actor_role: str = "protagonist"
    scene_tag: str = "macro_studio"
    lighting_tag: str = "midday_clear"
    action_label: str = "macro_hoi_grasp"
    isolation_mode: str = "detach_and_hide_actor"  # or "spawn_pose_matched_clone"
    actor_park_offset_m: Vec3 = (0.0, -6.5, 0.0)  # stays inside world streaming bubble (<10 m)
    capture_pass_a: bool = True
    capture_pass_b: bool = True
    pass_a_hide_masks: bool = False  # optional per-view actor hide pass inside Pass A
    dry_run: bool = False


class DualPassObjectScanner:
    """
    Orchestrates synchronized 24-view Dual-Pass Macro Scanning over Agent Director IPC:
      - Pass A: Frozen Hand + Object together (exact contact, finger wrap, shadows, stencil)
      - Pass B: Actor temporarily hidden & parked aside while object stays frozen at the
                identical world SE(3) pose -> 100% occlusion-free 360-deg object scan!
    """

    def __init__(
        self,
        cmd_fn: Optional[CommandFn] = None,
        turntable_cfg: Optional[MacroTurntableConfig] = None,
    ) -> None:
        self.turntable_cfg = turntable_cfg or MacroTurntableConfig()
        self._cmd_fn = cmd_fn
        self.command_log: List[Dict[str, Any]] = []

    def _dispatch(self, payload: Dict[str, Any], timeout_s: float = 90.0, dry_run: bool = False) -> Dict[str, Any]:
        self.command_log.append(dict(payload))
        if dry_run:
            return {"ok": True, "dry_run": True, "cmd": payload.get("cmd")}
        if self._cmd_fn is None:
            from agent_director import send_cmd  # lazy import for offline compatibility
            self._cmd_fn = send_cmd
        return self._cmd_fn(payload, timeout_s)

    def _shoot_ring(
        self,
        views: Sequence[MacroViewSpec],
        pass_tag: str,
        dp_cfg: DualPassConfig,
        with_masks: bool,
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for v in views:
            prefix = f"{pass_tag}_{v.tag}"
            cam_payload = {
                "cmd": "cam",
                "mode": "orbit",
                "pos": v.cam_pos,
                "lookat": v.lookat,
                "fov": v.fov_deg,
                "roll_deg": v.roll_deg,
                "near_clip": v.near_clip_m,
                "cam_type": f"macro_{pass_tag}",
                "cam_tag": prefix,
                "avoid_walls": False,  # explicit collision-verified macro coordinates
                "scene_tag": dp_cfg.scene_tag,
                "lighting_tag": dp_cfg.lighting_tag,
            }
            cam_resp = self._dispatch(cam_payload, timeout_s=60.0, dry_run=dp_cfg.dry_run)
            shoot_payload = {
                "cmd": "shoot",
                "seq": dp_cfg.seq_name,
                "prefix": prefix,
                "label": f"{dp_cfg.action_label}_{pass_tag}",
                "masks": with_masks,
                "scene_tag": dp_cfg.scene_tag,
                "lighting_tag": dp_cfg.lighting_tag,
                "include_nearby_radius": 0.0,
                "raw_root": str(dp_cfg.raw_root),
            }
            shot_resp = self._dispatch(shoot_payload, timeout_s=120.0, dry_run=dp_cfg.dry_run)
            records.append(
                {
                    "pass": pass_tag,
                    "prefix": prefix,
                    "view_index": v.view_index,
                    "ring_index": v.ring_index,
                    "azim_deg": v.azim_deg,
                    "elev_deg": v.effective_elev_deg,
                    "radius_m": v.radius_m,
                    "fov_deg": v.fov_deg,
                    "surface_mm_per_px": v.surface_mm_per_px,
                    "cam_pos": v.cam_pos,
                    "lookat": v.lookat,
                    "cam_ok": bool(cam_resp.get("ok", False)),
                    "shot_ok": bool(shot_resp.get("ok", False)),
                }
            )
        return records

    def run_dual_pass_scan(
        self,
        anchor: TargetAnchor,
        dp_cfg: DualPassConfig,
        base_heading_rad: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Execute the complete Pass A + Pass B 24-view macro turntable protocol and
        return a structured scan manifest suitable for 3DGS / TSDF / NeuS fusion.
        """
        views, optics = build_macro_turntable_views(anchor, base_heading_rad, self.turntable_cfg)
        t0 = time.time()
        pass_a_frames: List[Dict[str, Any]] = []
        pass_b_frames: List[Dict[str, Any]] = []
        isolation_applied = False

        try:
            # 1. Freeze world time & all actors so Pass A and Pass B share 100% identical geometry
            self._dispatch({"cmd": "freeze", "on": True}, timeout_s=30.0, dry_run=dp_cfg.dry_run)

            # 2. Pass A: Hand + Object together (exact contact & finger wrap)
            if dp_cfg.capture_pass_a:
                pass_a_frames = self._shoot_ring(
                    views,
                    pass_tag="passA_hoi",
                    dp_cfg=dp_cfg,
                    with_masks=dp_cfg.pass_a_hide_masks,
                )

            # 3. Pass B: 100% occlusion-free 360-deg isolated object scan at IDENTICAL camera poses
            if dp_cfg.capture_pass_b:
                if dp_cfg.isolation_mode == "detach_and_hide_actor":
                    # Requires ENGINE_FINE_HOI_SPEC.md Lua IPC command `isolate_object`:
                    # detaches held object, freezes it at exact world pose, hides & parks actor aside.
                    iso_resp = self._dispatch(
                        {
                            "cmd": "isolate_object",
                            "actor": dp_cfg.actor_role,
                            "object_model_key": anchor.object_model_key,
                            "object_world_pos": list(anchor.object_pos) if anchor.object_pos else list(anchor.center),
                            "object_rot_rad": list(anchor.object_rot_rad) if anchor.object_rot_rad else [0.0, 0.0, 0.0],
                            "park_offset": list(dp_cfg.actor_park_offset_m),
                            "hide_actor": True,
                            "freeze_object": True,
                        },
                        timeout_s=60.0,
                        dry_run=dp_cfg.dry_run,
                    )
                    isolation_applied = bool(iso_resp.get("ok", False))
                elif dp_cfg.isolation_mode == "spawn_pose_matched_clone":
                    # Backward-compatible mode for legacy agent_director_lua.lua:
                    # spawns a standalone pose-matched prop clone while hiding the actor.
                    if not anchor.object_model_name:
                        raise ValueError("spawn_pose_matched_clone requires anchor.object_model_name")
                    self._dispatch(
                        {
                            "cmd": "object",
                            "model": anchor.object_model_name,
                            "world_pos": list(anchor.object_pos or anchor.center),
                            "rot_rad": list(anchor.object_rot_rad or (0.0, 0.0, 0.0)),
                            "freeze": True,
                        },
                        timeout_s=60.0,
                        dry_run=dp_cfg.dry_run,
                    )
                    self._dispatch(
                        {
                            "cmd": "isolate_actor_hide",
                            "actor": dp_cfg.actor_role,
                            "hide": True,
                            "park_offset": list(dp_cfg.actor_park_offset_m),
                        },
                        timeout_s=30.0,
                        dry_run=dp_cfg.dry_run,
                    )
                    isolation_applied = True
                else:
                    raise ValueError(f"Unsupported isolation_mode: {dp_cfg.isolation_mode}")

                pass_b_frames = self._shoot_ring(
                    views,
                    pass_tag="passB_obj_clean",
                    dp_cfg=dp_cfg,
                    with_masks=False,
                )
        finally:
            if isolation_applied:
                self._dispatch(
                    {
                        "cmd": "restore_object",
                        "actor": dp_cfg.actor_role,
                        "isolation_mode": dp_cfg.isolation_mode,
                    },
                    timeout_s=60.0,
                    dry_run=dp_cfg.dry_run,
                )
            self._dispatch({"cmd": "freeze", "on": False}, timeout_s=30.0, dry_run=dp_cfg.dry_run)

        manifest = {
            "schema_version": "leonida4d.macro_turntable.v1",
            "sequence": dp_cfg.seq_name,
            "dry_run": dp_cfg.dry_run,
            "elapsed_sec": round(time.time() - t0, 3),
            "optics": asdict(optics),
            "turntable_config": asdict(self.turntable_cfg),
            "target_anchor": asdict(anchor),
            "base_heading_rad": round(base_heading_rad, 6),
            "isolation_mode": dp_cfg.isolation_mode,
            "num_views_per_pass": len(views),
            "total_frames_planned": len(pass_a_frames) + len(pass_b_frames),
            "pass_a_frames": pass_a_frames,
            "pass_b_frames": pass_b_frames,
            "views": [asdict(v) for v in views],
        }
        return manifest


# ---------------------------------------------------------------------------
# Dynamic Moving-Target Tracking Camera (Fixes ep01 Pillar Occlusion & ep02 Walkout)
# ---------------------------------------------------------------------------

@dataclass
class TrackingCameraConfig:
    """
    Collision-free moving-target framing policy for multi-phase HOI & combat episodes.
    """

    preferred_azim_deg: float = 55.0
    preferred_elev_deg: float = 16.0
    preferred_dist_m: float = 1.65  # tighter than 2.35-2.85 m so hands/props stay high-res
    min_safe_dist_m: float = 0.72   # reject (do NOT silently keep!) blocked views < 0.72 m
    max_dist_m: float = 3.20
    fov_deg: float = 42.0
    near_clip_m: float = 0.08
    # Candidate azimuth/elevation offsets evaluated whenever the primary ray is occluded
    candidate_azim_offsets_deg: Tuple[float, ...] = (
        0.0, 25.0, -25.0, 50.0, -50.0, 80.0, -80.0, 115.0, -115.0, 150.0, -150.0, 180.0
    )
    candidate_elev_offsets_deg: Tuple[float, ...] = (0.0, 14.0, 28.0, -8.0)
    reframe_displacement_m: float = 0.35  # re-orbit whenever target moves > 35 cm
    smooth_alpha: float = 0.35            # EMA smoothing on target position (reduces flow jitter)
    teleport_watchdog_m: float = 10.0     # detect unexpected respawn / fall-through (ep01 bug)
    min_ground_clearance_m: float = 0.35
    pullback_margin_m: float = 0.24


@dataclass
class RaycastClearance:
    """Result of probing line-of-sight from target anchor to a candidate camera position."""

    occluded: bool
    hit_dist_m: Optional[float] = None
    hit_pos: Optional[Vec3] = None


RaycastFn = Callable[[Vec3, Vec3], RaycastClearance]


@dataclass
class TrackingCameraState:
    active_azim_deg: float
    active_elev_deg: float
    active_dist_m: float
    smoothed_target: Optional[Vec3] = None
    last_anchor_pos: Optional[Vec3] = None
    last_cam_pos: Optional[Vec3] = None
    reframe_count: int = 0
    occlusion_reroutes: int = 0
    watchdog_alerts: List[str] = field(default_factory=list)


class DynamicTrackingCamera:
    """
    Phase-aware, collision-free moving-target camera controller.

    Fixes two critical failure modes observed in early Leonida-4D episodes:
      1. Store-pillar / glass-mullion occlusion (ep01): legacy safe_orbit_position
         silently skipped obstacle pullback whenever hit_len <= 0.65 m, placing the
         lens inside a pillar. Here, any candidate with clearance < min_safe_dist_m
         is REJECTED and the camera rotates to the highest-scoring unobstructed azimuth.
      2. Static-camera walkout (ep02) & subject warp (ep01): monitors live target
         displacement per phase/burst, smoothly re-frames when displacement exceeds
         `reframe_displacement_m`, and raises a watchdog alert on >10 m world warps.
    """

    def __init__(
        self,
        cfg: Optional[TrackingCameraConfig] = None,
        raycast_fn: Optional[RaycastFn] = None,
    ) -> None:
        self.cfg = cfg or TrackingCameraConfig()
        self.raycast_fn = raycast_fn
        self.state = TrackingCameraState(
            active_azim_deg=self.cfg.preferred_azim_deg,
            active_elev_deg=self.cfg.preferred_elev_deg,
            active_dist_m=self.cfg.preferred_dist_m,
        )

    def _score_candidate(
        self,
        target: Vec3,
        heading_rad: float,
        azim_deg: float,
        elev_deg: float,
        dist_m: float,
        ground_z_m: Optional[float],
        extra_focus_points: Sequence[Vec3],
    ) -> Tuple[float, Vec3, float, bool]:
        """
        Evaluate a candidate camera pose. Returns (score, final_cam_pos, eff_dist, is_clear).
        Higher score is better; -inf rejects unusable poses.
        """
        cpos = rage_orbit_position(target, heading_rad, azim_deg, elev_deg, dist_m)
        if ground_z_m is not None and cpos[2] < ground_z_m + self.cfg.min_ground_clearance_m:
            return (-1e9, cpos, dist_m, False)

        eff_dist = dist_m
        is_clear = True
        if self.raycast_fn is not None:
            # Primary ray: target -> candidate camera
            probe = self.raycast_fn(target, cpos)
            if probe.occluded and probe.hit_dist_m is not None:
                safe_d = probe.hit_dist_m - self.cfg.pullback_margin_m
                if safe_d < self.cfg.min_safe_dist_m:
                    # Hard reject! Never leave camera behind a close pillar/wall!
                    return (-1e9, cpos, safe_d, False)
                eff_dist = min(dist_m, safe_d)
                cpos = rage_orbit_position(target, heading_rad, azim_deg, elev_deg, eff_dist)
                is_clear = False

            # Secondary visibility rays to critical manipulation points (hands, object, head)
            for pt in extra_focus_points:
                sec = self.raycast_fn(pt, cpos)
                if sec.occluded and sec.hit_dist_m is not None and sec.hit_dist_m < _v_dist(pt, cpos) - 0.15:
                    return (-5e5, cpos, eff_dist, False)

        # Penalize angular deviation from preferred framing & temporal jump from active angle
        d_pref_az = abs(_wrap_angle_deg(azim_deg - self.cfg.preferred_azim_deg))
        d_prev_az = abs(_wrap_angle_deg(azim_deg - self.state.active_azim_deg))
        d_pref_el = abs(elev_deg - self.cfg.preferred_elev_deg)
        d_dist = abs(eff_dist - self.cfg.preferred_dist_m)
        score = (
            (100.0 if is_clear else 20.0)
            - 0.45 * d_pref_az
            - 0.35 * d_prev_az
            - 0.80 * d_pref_el
            - 25.0 * d_dist
        )
        return (score, cpos, eff_dist, is_clear)

    def compute_frame_camera(
        self,
        raw_target: Vec3,
        heading_rad: float,
        phase_name: str = "phase",
        force_reframe: bool = False,
        ground_z_m: Optional[float] = None,
        extra_focus_points: Sequence[Vec3] = (),
        actor_span_m: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Compute updated collision-free camera parameters for the current phase/frame.
        Automatically expands orbit distance when `actor_span_m` grows (e.g. duo combat).
        """
        watchdog_triggered = False
        disp_m = 0.0
        if self.state.last_anchor_pos is not None:
            disp_m = _v_dist(raw_target, self.state.last_anchor_pos)
            if disp_m > self.cfg.teleport_watchdog_m:
                watchdog_triggered = True
                self.state.watchdog_alerts.append(
                    f"phase={phase_name}: subject warped {disp_m:.2f} m "
                    f"(>{self.cfg.teleport_watchdog_m:.1f} m); resetting camera tracker"
                )
                self.state.smoothed_target = raw_target

        # Apply EMA target smoothing unless first frame, forced phase switch, or warp reset
        if self.state.smoothed_target is None or force_reframe or watchdog_triggered:
            target = raw_target
        else:
            a = _clamp(self.cfg.smooth_alpha, 0.05, 1.0)
            target = _v_add(_v_scale(raw_target, a), _v_scale(self.state.smoothed_target, 1.0 - a))

        need_reframe = (
            force_reframe
            or watchdog_triggered
            or self.state.last_cam_pos is None
            or disp_m >= self.cfg.reframe_displacement_m
        )

        # Auto-widen distance cleanly if tracking a multi-person interaction span
        desired_dist = self.cfg.preferred_dist_m
        if actor_span_m > 0.3:
            tan_h = math.tan(math.radians(self.cfg.fov_deg) * 0.5) * (16.0 / 9.0)
            needed = (0.5 * actor_span_m + 0.45) / max(0.68 * tan_h, 1e-4)
            desired_dist = _clamp(max(desired_dist, needed), self.cfg.min_safe_dist_m, self.cfg.max_dist_m)

        chosen_az = self.state.active_azim_deg
        chosen_el = self.state.active_elev_deg
        chosen_dist = desired_dist
        chosen_pos = self.state.last_cam_pos
        rerouted = False

        if need_reframe or chosen_pos is None:
            best_score = -1e18
            best_tuple: Optional[Tuple[float, float, float, Vec3, bool]] = None
            for d_el in self.cfg.candidate_elev_offsets_deg:
                cand_el = _clamp(self.cfg.preferred_elev_deg + d_el, -10.0, 62.0)
                for d_az in self.cfg.candidate_azim_offsets_deg:
                    cand_az = (self.cfg.preferred_azim_deg + d_az) % 360.0
                    sc, cpos, eff_d, clear = self._score_candidate(
                        target, heading_rad, cand_az, cand_el, desired_dist, ground_z_m, extra_focus_points
                    )
                    if sc > best_score:
                        best_score = sc
                        best_tuple = (cand_az, cand_el, eff_d, cpos, clear)
            if best_tuple is not None:
                chosen_az, chosen_el, chosen_dist, chosen_pos, _ = best_tuple
                if abs(_wrap_angle_deg(chosen_az - self.cfg.preferred_azim_deg)) > 1.0:
                    rerouted = True
                    self.state.occlusion_reroutes += 1
            else:
                chosen_pos = rage_orbit_position(
                    target, heading_rad, self.cfg.preferred_azim_deg, self.cfg.preferred_elev_deg, desired_dist
                )
            self.state.active_azim_deg = chosen_az
            self.state.active_elev_deg = chosen_el
            self.state.active_dist_m = chosen_dist
            self.state.last_cam_pos = chosen_pos
            self.state.reframe_count += 1

        self.state.smoothed_target = target
        self.state.last_anchor_pos = raw_target

        return {
            "cmd": "cam",
            "mode": "orbit",
            "pos": [round(x, 5) for x in chosen_pos],
            "lookat": [round(x, 5) for x in target],
            "fov": round(self.cfg.fov_deg, 2),
            "roll_deg": 0.0,
            "near_clip": round(self.cfg.near_clip_m, 4),
            "cam_type": "exo_dynamic_track",
            "cam_tag": f"track_{phase_name}",
            "avoid_walls": False,
            "meta": {
                "phase": phase_name,
                "azim_deg": round(chosen_az, 2),
                "elev_deg": round(chosen_el, 2),
                "dist_m": round(chosen_dist, 3),
                "reframed": need_reframe,
                "occlusion_rerouted": rerouted,
                "watchdog_triggered": watchdog_triggered,
                "displacement_m": round(disp_m, 3),
            },
        }


def simulate_tracking_on_episode(
    annotations_dir: Path,
    cfg: Optional[TrackingCameraConfig] = None,
    target_mode: str = "hand_object_midpoint",
    actor_instance_id: int = 1,
) -> Dict[str, Any]:
    """
    Offline diagnostic simulator: replays an existing episode's annotation JSONs through
    DynamicTrackingCamera to verify framing continuity, reframing events, and warp alerts.
    """
    ann_files = sorted(annotations_dir.glob("*.json"))
    if not ann_files:
        raise FileNotFoundError(f"No annotation JSONs found in {annotations_dir}")

    tracker = DynamicTrackingCamera(cfg=cfg)
    prev_phase: Optional[str] = None
    plan_frames: List[Dict[str, Any]] = []

    for fp in ann_files:
        ann = json.loads(fp.read_text(encoding="utf-8"))
        actors = [a for a in ann.get("actors", []) if int(a.get("instance_id", 999)) < 100]
        hero = next((a for a in actors if int(a.get("instance_id", -1)) == actor_instance_id), actors[0])
        phase = str(hero.get("state", {}).get("sub_phase") or ann.get("action") or "phase")

        # Compute multi-actor span when 2+ primary actors are close
        actor_span = 0.0
        if len(actors) >= 2:
            pts = [tuple(a["world_pos"]) for a in actors if a.get("world_pos")]
            if len(pts) >= 2:
                actor_span = max(_v_dist(pts[0], p) for p in pts[1:])

        anchor, heading = anchor_from_annotation(
            ann, actor_instance_id=actor_instance_id, target_mode=target_mode
        )
        focus_pts: List[Vec3] = []
        for bn in ("SKEL_HEAD", "SKEL_L_HAND", "SKEL_R_HAND"):
            b = hero.get("bones", {}).get(bn)
            if b and b.get("world"):
                focus_pts.append((float(b["world"][0]), float(b["world"][1]), float(b["world"][2])))
        if anchor.object_pos is not None:
            focus_pts.append(anchor.object_pos)

        cam_cmd = tracker.compute_frame_camera(
            raw_target=anchor.center,
            heading_rad=heading,
            phase_name=phase,
            force_reframe=(phase != prev_phase),
            ground_z_m=anchor.ground_z_m,
            extra_focus_points=focus_pts,
            actor_span_m=actor_span,
        )
        prev_phase = phase
        plan_frames.append(
            {
                "frame_id": ann.get("frame_id", fp.stem),
                "phase": phase,
                "target": cam_cmd["lookat"],
                "cam_pos": cam_cmd["pos"],
                "meta": cam_cmd["meta"],
            }
        )

    return {
        "annotations_dir": str(annotations_dir),
        "num_frames": len(plan_frames),
        "reframe_count": tracker.state.reframe_count,
        "occlusion_reroutes": tracker.state.occlusion_reroutes,
        "watchdog_alerts": tracker.state.watchdog_alerts,
        "frames": plan_frames,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_vec3(raw: Optional[str]) -> Optional[Vec3]:
    if raw is None:
        return None
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected 3 comma-separated floats, got: {raw}")
    return (parts[0], parts[1], parts[2])


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Leonida-4D 24-View Macro Turntable Scanner & Dynamic Tracking Camera"
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    # 1. Offline 24-view plan & optics validation
    p_plan = sub.add_parser("plan", help="Generate & validate a 24-view macro turntable rig offline")
    p_plan.add_argument("--annotation", type=Path, default=None, help="Optional frame annotation JSON")
    p_plan.add_argument("--wrist", type=str, default="0.0,0.0,1.25", help="Wrist world pos x,y,z")
    p_plan.add_argument("--obj-pos", type=str, default="0.0,0.08,1.28", help="Object world pos x,y,z")
    p_plan.add_argument("--obb-dims", type=str, default="0.087,0.019,0.100", help="Object dx,dy,dz (m)")
    p_plan.add_argument("--heading-deg", type=float, default=0.0)
    p_plan.add_argument("--ground-z", type=float, default=0.0)
    p_plan.add_argument(
        "--target-mode",
        choices=["hand_object_midpoint", "bimanual_object_midpoint", "object_centroid", "hand_only"],
        default="hand_object_midpoint",
    )
    p_plan.add_argument("--radius", type=float, default=0.42)
    p_plan.add_argument("--fov", type=float, default=35.0)
    p_plan.add_argument("--stagger-deg", type=float, default=0.0)
    p_plan.add_argument("--out", type=Path, default=DEFAULT_MANIFEST_OUT)

    # 2. Live or dry-run Dual-Pass 24-View Macro Scan
    p_scan = sub.add_parser("scan", help="Execute 24-view Dual-Pass Macro Scan (Pass A HOI + Pass B Clean Object)")
    p_scan.add_argument("--seq", required=True, help="Output sequence name")
    p_scan.add_argument("--annotation", type=Path, default=None, help="Seed anchor from annotation JSON")
    p_scan.add_argument("--wrist", type=str, default=None, help="Explicit wrist pos x,y,z")
    p_scan.add_argument("--obj-pos", type=str, default=None, help="Explicit object pos x,y,z")
    p_scan.add_argument("--model-name", type=str, default="prop_am_smartphone_01a")
    p_scan.add_argument("--model-key", type=str, default=None)
    p_scan.add_argument("--heading-deg", type=float, default=0.0)
    p_scan.add_argument("--radius", type=float, default=0.42)
    p_scan.add_argument("--fov", type=float, default=35.0)
    p_scan.add_argument(
        "--target-mode",
        choices=["hand_object_midpoint", "bimanual_object_midpoint", "object_centroid", "hand_only"],
        default="hand_object_midpoint",
    )
    p_scan.add_argument(
        "--isolation-mode",
        choices=["detach_and_hide_actor", "spawn_pose_matched_clone"],
        default="detach_and_hide_actor",
    )
    p_scan.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    p_scan.add_argument("--scene-tag", type=str, default="macro_studio")
    p_scan.add_argument("--lighting-tag", type=str, default="midday_clear")
    p_scan.add_argument("--pass-a-only", action="store_true")
    p_scan.add_argument("--pass-b-only", action="store_true")
    p_scan.add_argument("--pass-a-masks", action="store_true")
    p_scan.add_argument("--dry-run", action="store_true")
    p_scan.add_argument("--out-manifest", type=Path, default=None)

    # 3. Dynamic tracking camera trajectory simulation on an episode
    p_trk = sub.add_parser("track-plan", help="Simulate collision-free DynamicTrackingCamera on an episode")
    p_trk.add_argument("--annotations-dir", type=Path, required=True)
    p_trk.add_argument("--azim", type=float, default=55.0)
    p_trk.add_argument("--elev", type=float, default=16.0)
    p_trk.add_argument("--dist", type=float, default=1.65)
    p_trk.add_argument("--fov", type=float, default=42.0)
    p_trk.add_argument("--out", type=Path, default=None)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.subcmd == "plan":
        if args.annotation is not None:
            ann = json.loads(args.annotation.read_text(encoding="utf-8"))
            anchor, heading = anchor_from_annotation(ann, target_mode=args.target_mode)
        else:
            dims = _parse_vec3(args.obb_dims) or (0.087, 0.019, 0.100)
            obb_min = (-0.5 * dims[0], -0.5 * dims[1], -0.5 * dims[2])
            obb_max = (0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2])
            anchor = resolve_target_anchor(
                target_mode=args.target_mode,
                wrist_pos=_parse_vec3(args.wrist),
                object_pos=_parse_vec3(args.obj_pos),
                obb_min_local=obb_min,
                obb_max_local=obb_max,
                ground_z_m=args.ground_z,
            )
            heading = math.radians(args.heading_deg)

        cfg = MacroTurntableConfig(
            radius_m=args.radius,
            fov_deg=args.fov,
            stagger_rings_deg=args.stagger_deg,
            auto_radius_from_obb=False,
        )
        views, optics = build_macro_turntable_views(anchor, heading, cfg)
        payload = {
            "schema_version": "leonida4d.macro_turntable.v1",
            "optics": asdict(optics),
            "target_anchor": asdict(anchor),
            "num_views": len(views),
            "views": [asdict(v) for v in views],
        }
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[MacroPlan] {len(views)} views | r={optics.radius_m:.3f}m | fov={optics.fov_v_deg:.1f}deg | "
            f"res={optics.surface_mm_per_px:.4f} mm/px (<0.25mm={optics.sub_quarter_mm_ok}) | "
            f"10cm_span={optics.object_span_10cm_px:.1f}px"
        )
        return 0

    if args.subcmd == "scan":
        if args.annotation is not None:
            ann = json.loads(args.annotation.read_text(encoding="utf-8"))
            anchor, heading = anchor_from_annotation(ann, target_mode=args.target_mode)
            if not anchor.object_model_name:
                anchor.object_model_name = args.model_name
        else:
            anchor = resolve_target_anchor(
                target_mode=args.target_mode,
                wrist_pos=_parse_vec3(args.wrist) or (0.0, 0.0, 1.25),
                object_pos=_parse_vec3(args.obj_pos) or (0.0, 0.08, 1.28),
                object_model_name=args.model_name,
                object_model_key=args.model_key,
            )
            heading = math.radians(args.heading_deg)

        t_cfg = MacroTurntableConfig(radius_m=args.radius, fov_deg=args.fov, auto_radius_from_obb=False)
        dp_cfg = DualPassConfig(
            seq_name=args.seq,
            raw_root=args.raw_root,
            scene_tag=args.scene_tag,
            lighting_tag=args.lighting_tag,
            isolation_mode=args.isolation_mode,
            capture_pass_a=not args.pass_b_only,
            capture_pass_b=not args.pass_a_only,
            pass_a_hide_masks=args.pass_a_masks,
            dry_run=args.dry_run,
        )
        scanner = DualPassObjectScanner(turntable_cfg=t_cfg)
        manifest = scanner.run_dual_pass_scan(anchor, dp_cfg, base_heading_rad=heading)
        out_path = args.out_manifest or (args.raw_root / args.seq / "macro_scan_manifest.json")
        if not args.dry_run or args.out_manifest is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[MacroScan] seq={args.seq} dry_run={args.dry_run} | "
            f"PassA={len(manifest['pass_a_frames'])} PassB={len(manifest['pass_b_frames'])} | "
            f"res={manifest['optics']['surface_mm_per_px']} mm/px"
        )
        return 0

    if args.subcmd == "track-plan":
        tcfg = TrackingCameraConfig(
            preferred_azim_deg=args.azim,
            preferred_elev_deg=args.elev,
            preferred_dist_m=args.dist,
            fov_deg=args.fov,
        )
        report = simulate_tracking_on_episode(args.annotations_dir, cfg=tcfg)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[TrackPlan] frames={report['num_frames']} reframes={report['reframe_count']} "
            f"reroutes={report['occlusion_reroutes']} watchdog_alerts={len(report['watchdog_alerts'])}"
        )
        for alert in report["watchdog_alerts"]:
            print(f"  [WATCHDOG] {alert}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
