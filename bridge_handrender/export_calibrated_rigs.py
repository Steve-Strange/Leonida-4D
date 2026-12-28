"""Extract E01-04 and Cube 1.5 calibrated spherical orbit rig specs for GTA VI mirroring."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

HANDRENDER_ROOT = Path("./third_party/handrender")
sys.path.insert(0, str(HANDRENDER_ROOT))
from v2_windows import calibrated_rig, E01_CAL, CAL as CUBE15_CAL, E01_GROUPS


def round_cam(sn_int: int, c: dict, role: str, tabletop_r: float | None = None, tabletop_hfov: float | None = None) -> dict:
    out = dict(
        camera_id=int(sn_int),
        reference_sn=str(c["reference_sn"]),
        role=role,
        azimuth_deg=round(float(c["azimuth_deg"]), 2),
        elev_deg=round(float(c["elev_deg"]), 2),
        roll_deg=round(float(c["roll_deg"]), 2),
        radius_m=round(float(c["radius_m"]), 3),
        hfov_deg=round(float(c["hfov"]), 2),
        vfov_deg=round(float(c["vfov"]), 2),
    )
    if tabletop_r is not None:
        out["handrender_tabletop_radius_m"] = round(float(tabletop_r), 3)
    if tabletop_hfov is not None:
        out["handrender_tabletop_hfov_deg"] = round(float(tabletop_hfov), 2)
    return out


def build_summary() -> dict:
    e01 = calibrated_rig(E01_CAL, True)
    c15 = calibrated_rig(CUBE15_CAL, False)

    # E01-04 tabletop radius interpolation matches v2_windows.py sample()
    e01_radii = [c["radius_m"] for c in e01["cameras"].values()]
    e01_rmin, e01_rmax = min(e01_radii), max(e01_radii)

    e01_roles = {
        21: "front_mid",
        49: "front_right_high",
        19: "front_left_high",
        5:  "left_side",
        63: "front_right_side",
        62: "rear_right_side_low",
        17: "rear_left_low",
        45: "rear_right_very_low",
        61: "rear_left_mid_low",
        25: "front_left_overhead",
        56: "left_overhead",
        64: "right_overhead",
    }
    # Top 8 representative E01-04 views (2 per E01_GROUPS quadrant: Front, Side, Rear, Overhead)
    e01_top8_ids = [21, 49, 5, 62, 17, 45, 25, 64]

    e01_all = []
    for sn in sorted(e01["cameras"]):
        c = e01["cameras"][sn]
        tr = float(np.interp(c["radius_m"], [e01_rmin, e01_rmax], [1.0, 1.85]))
        thfov = float(np.clip(c["hfov"], 38.0, 58.0))
        e01_all.append(round_cam(sn, c, e01_roles.get(sn, "exo"), tr, thfov))

    e01_top8 = [next(x for x in e01_all if x["camera_id"] == sn) for sn in e01_top8_ids]

    c15_roles = {
        32: "front_ultra_low",
        35: "front_mid_inverted_roll",
        36: "front_left_ultra_low",
        43: "front_right_mid",
        52: "front_right_low",
        60: "left_side_low",
        58: "right_side_mid_high",
        3:  "left_mid_inverted_roll",
        28: "front_left_low_roll90",
        30: "right_high_inverted_roll",
        26: "rear_right_high",
        12: "front_overhead_inverted_roll",
    }
    # Top 8 representative Cube 1.5 views covering front/low-angle/side/rear/overhead/inverted-roll
    c15_top8_ids = [32, 35, 36, 43, 60, 58, 26, 12]
    c15_all = [round_cam(sn, c15["cameras"][sn], c15_roles.get(sn, "exo")) for sn in sorted(c15["cameras"])]
    c15_top8 = [next(x for x in c15_all if x["camera_id"] == sn) for sn in c15_top8_ids]

    return {
        "convention": {
            "world_axes": "+X right, +Y forward (subject faces +Y), +Z up",
            "spherical_ray": "ray = [sin(az)*cos(el), cos(az)*cos(el), sin(el)]; eye = aim + radius_m * ray",
            "azimuth_deg": "0=front (+Y), +90=right (+X), -90=left (-X), +-180=rear (-Y)",
            "elev_deg": "angle above horizon (0=horizontal, +90=overhead)",
            "roll_deg": "OpenCV camera roll around optical axis (+Z_cam), atan2(-R[0,2], -R[1,2])",
            "sensor_aspect_note": "Raw E01-04 & Cube 1.5 sensors are portrait 3000x4096 (vfov > hfov). In GTA VI (16:9 landscape), match vfOV or hfOV explicitly and record both.",
        },
        "e01_04": {
            "source_json": e01["path"],
            "center_m": [round(float(x), 4) for x in e01["center_m"]],
            "up": [round(float(x), 5) for x in e01["up"]],
            "front": [round(float(x), 5) for x in e01["front"]],
            "top8_representative": e01_top8,
            "all_12_cameras": e01_all,
        },
        "cube15": {
            "source_json": c15["path"],
            "center_m": [round(float(x), 4) for x in c15["center_m"]],
            "anchor_max_deg": round(float(c15["anchor_max_deg"]), 5),
            "up": [round(float(x), 5) for x in c15["up"]],
            "front": [round(float(x), 5) for x in c15["front"]],
            "top8_representative": c15_top8,
            "all_12_cameras": c15_all,
        },
    }


if __name__ == "__main__":
    summary = build_summary()
    out_path = Path(__file__).resolve().parent / "calibrated_rigs_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    for rig_name in ("e01_04", "cube15"):
        print(f"\n=== {rig_name.upper()} TOP 8 REPRESENTATIVE ===")
        for c in summary[rig_name]["top8_representative"]:
            extra = f" (tabletop r={c['handrender_tabletop_radius_m']}m)" if "handrender_tabletop_radius_m" in c else ""
            print(f"  SN {c['camera_id']:05d} [{c['role']:28s}]: az={c['azimuth_deg']:+7.2f} el={c['elev_deg']:5.2f} roll={c['roll_deg']:+7.2f} r={c['radius_m']:.3f}m hfov={c['hfov_deg']:.2f} vfov={c['vfov_deg']:.2f}{extra}")
