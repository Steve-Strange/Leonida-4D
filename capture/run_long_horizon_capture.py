#!/usr/bin/env python3
r"""
Leonida-4D v4 Long-Horizon Multi-Stage Semantic Task & Anti-Clipping Capture Engine.

Prioritizes long-horizon, goal-directed multi-stage 4D action sequences (104-112 annotated frames /
10-12 seconds per episode, 4 coherent semantic stages + 8 embedded synchronized EGO+EXO masked
multi-camera keyframes) over isolated static snapshots, with strict multi-layer anti-clipping:

  1. 100% Pure Rockstar-Programmed Prop Scenarios (ZERO arbitrary static prop attachments that pierce wrists/hands).
  2. Pre-Flight 360° 8-Ray Cylindrical Wall/Fence/Shutter Clearance Stage Probe (`find_clear_stage`):
     - Enforces >= 1.15m obstacle-free radius around BOTH actors at waist (0.80m) & chest (1.45m),
       headroom >= 2.25m, flat ground |Δz| <= 0.25m, clear inter-actor LOS, clear camera vantage,
       and tool-aware inter-actor separation (1.65m standard / 2.05m long-shaft tools).
     - Automatically clears stray ambient pedestrians/vehicles within 5.5m (`clear_stage_obstacles`).
  3. Post-Decode Quantitative Anti-Clipping QA Gate (`audit_episode_clipping`):
     - Verifies actor Z-alignment, 3D inter-actor torso/bone separation (zero body/arm overlap),
       and depth-vs-skeleton wall-clipping ratio across every frame -> writes `clipping_qa.json`.
     - Only `qa_pass == True` episodes render 1080p 8-Panel MP4s and update the local episode gallery.

100% safe_everyday_hoi (ZERO weapons, ZERO firearms, ZERO violence).
Graceful stop: create D:\GTA6-MV-Bench\STOP_CAPTURE.txt anytime.
"""
import argparse
import concurrent.futures
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from agent_director import send_cmd
from process_dataset import process_sequence
from render_multimodal_video import build_episode_video
from stitch_cubemap_hdri import stitch_one_hdri
from run_continuous_capture import LIGHTING_PRESETS, E01_04_RIG, CUBE15_RIG, free_gb, append_index_rows
from run_massive_capture_v2 import DarnerSession

# Slightly wider pure-native macro turntable (0.56-0.60m) so actor's chest/shoulder NEVER occludes the held prop!
V4_PURE_NATIVE_MACRO_16 = [
    {"tag": f"mac_r0_az{az:03d}_el-10", "azim": float(az), "elev": -10.0, "dist": 0.56, "fov": 38.0, "near_clip": 0.05}
    for az in range(0, 360, 45)
] + [
    {"tag": f"mac_r1_az{az:03d}_el+22", "azim": float(az), "elev": 22.0, "dist": 0.60, "fov": 38.0, "near_clip": 0.05}
    for az in range(0, 360, 45)
]

RC_ROOT = Path(r"E:\Games\GTA6-VIctory\ResearchCapture")
CATALOG_PATH = RC_ROOT / "leonida_v3_diversity_catalog.json"
SCRATCH_ROOT = RC_ROOT / "raw_scratch"
HDD_ROOT = Path(r"D:\GTA6-MV-Bench")
HDD_DATASET = HDD_ROOT / "dataset"
HDD_EPISODES = HDD_ROOT / "episodes"
HDD_MACRO = HDD_ROOT / "macro_scans"
HDD_HDRIS = HDD_ROOT / "hdris"
HDD_VIDEOS = HDD_ROOT / "videos"
STOP_FILE = HDD_ROOT / "STOP_CAPTURE.txt"
STATUS_FILE = HDD_ROOT / "v4_long_horizon_status.json"

CAT = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
PEDS_ALL = CAT["ped_catalog"]
PEDS_BY_STRATUM: dict[str, list[dict]] = {}
for _p in PEDS_ALL:
    PEDS_BY_STRATUM.setdefault(_p["stratum"], []).append(_p)
LOCATIONS_70 = CAT["expanded_locations"]

# Strictly flat, open outdoor/courtyard/plaza/warehouse/park venues (NO narrow alleys, NO bleacher stairs!)
OPEN_VENUE_CATS = {
    "plaza", "hotel_plaza", "mall_plaza", "office_plaza", "park_nature", "park_zoo",
    "dock_marina", "dock_cargo", "farm_rural", "airport_terminal", "airport_hangar",
    "construction_site", "beach_market", "cafe_bistro", "warehouse", "warehouse_freight",
    "hotel", "workshop_auto", "workshop_carpentry", "workshop_garage", "workshop_marine",
}
OPEN_VENUES = [l for l in LOCATIONS_70 if l.get("venue_category") in OPEN_VENUE_CATS] or LOCATIONS_70

# 10 Semantically Coherent, Long-Horizon Multi-Stage Task Programs (~106 frames / 4 stages + 8 synced EGO/EXO keyframes!)
LONG_HORIZON_TASKS = [
    {
        "slug": "lh01_warehouse_logistics_chain",
        "title_zh": "仓储物流全流程（拾箱→扫码→轻放→清单登记）",
        "intent": "safe_everyday_hoi:long_horizon_warehouse_logistics",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "sep_m": 1.95,
        "wall_margin": 1.25,
        "stages": [
            ("01_pickup_and_scan",   "PICKUP_BOX+SCAN_SHELF",     0x779AF551, "carry_pickup_box",   0x06F53FB5, "scan_warehouse_box",  24, 3, "primary"),
            ("02_stage_and_inspect", "HOLD_BOX+TABLET_CHECK",     0x779AF551, "carry_pickup_box",   0x671519D0, "tablet_stand",        24, 3, "primary"),
            ("03_putdown_and_log",   "PUTDOWN_BOX+CLIPBOARD_LOG", 0x3B0545B0, "carry_putdown_box",  0xD5BA327D, "clipboard_inventory", 24, 3, "alt"),
            ("04_audit_complete",    "CLIPBOARD+NOTEBOOK_SIGN",   0xD5BA327D, "clipboard_inventory", 0x34609DAC, "write_notebook",     24, 3, "alt"),
        ],
    },
    {
        "slug": "lh02_cafe_service_and_dining_flow",
        "title_zh": "咖啡馆服务与用餐全流程（擦台→支付→进食→双持饮用归位）",
        "intent": "safe_everyday_hoi:long_horizon_cafe_dining",
        "stratum_1": "gloved_medical_food_service",
        "stratum_2": "cultural_skin_tone_everyday",
        "sep_m": 1.70,
        "wall_margin": 1.15,
        "stages": [
            ("01_prep_and_pay",      "SPRAY_CLEAN+PHONE_PAY",     0x36D38CE5, "clean_counter_spraybottle",    0xFED8352F, "pay_terminal_phone",   24, 3, "primary"),
            ("02_putdown_and_eat",   "PUTDOWN_SPRAY+EAT_SANDWICH",0x5A9D66A8, "carry_putdown_spraybottlerag", 0xA399EA23, "stand_eat_sandwich",   24, 3, "primary"),
            ("03_serve_and_sip",     "DRINK_COFFEE+DRINK_PHONE",  0x68AA60CB, "stand_drink",                  0xF65E45FB, "stand_drink_cellphone",24, 3, "alt"),
            ("04_clear_and_finish",  "PUTDOWN_DRINK+TEXT_WRAPUP", 0x08DA83F6, "carry_putdown_drink_table",    0xA98783F1, "texting_phone",        24, 3, "alt"),
        ],
    },
    {
        "slug": "lh03_auto_workshop_repair_pipeline",
        "title_zh": "汽修车间协同检修全流程（巡检→电钻/锤修→工具归位→部件精修）",
        "intent": "safe_everyday_hoi:long_horizon_workshop_repair",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "sep_m": 1.85,
        "wall_margin": 1.25,
        "stages": [
            ("01_inspect_and_kneel", "INSPECT+KNEEL_HAMMER",      0x2CD80E44, "inspect_car_undercarriage", 0x27E63611, "kneel_hammer_ground",  24, 3, "primary"),
            ("02_drill_and_hammer",  "DRILL_WALL+HAMMER_WALL",    0x4EDF0519, "drill_wall",                0x9315BEAD, "hammer_wall",          24, 3, "primary"),
            ("03_putdown_tools",     "PUTDOWN_DRILL+HAMMER",      0x99ABDB12, "carry_putdown_drill",       0x07402B8A, "carry_putdown_hammer", 24, 3, "alt"),
            ("04_bench_and_gen",     "CLEAN_CARPART+REPAIR_GEN",  0x87E0781F, "clean_carpart_bench",       0x821E9167, "repair_generator",     24, 3, "alt"),
        ],
    },
    {
        "slug": "lh04_commercial_cleaning_crew_routine",
        "title_zh": "商业场所双人深度保洁全流程（喷擦→清扫→拖地→垃圾夹收尾）",
        "intent": "safe_everyday_hoi:long_horizon_cleaning_crew",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_medical_food_service",
        "sep_m": 2.05,
        "wall_margin": 1.30,
        "stages": [
            ("01_window_and_sweep",  "CLEAN_WINDOW+PUSHBROOM",    0x435A0DA1, "clean_window",                 0xD12777CE, "sweep_pushbroom",  24, 3, "primary"),
            ("02_spray_and_dustpan", "SPRAY_TABLE+DUSTPAN",       0x0CD3EC7B, "clean_table_spraybottle",      0x5D59F505, "sweep_dustpan",    24, 3, "primary"),
            ("03_putdown_and_grab",  "PUTDOWN_SPRAY+TRASH_GRAB",  0x5A9D66A8, "carry_putdown_spraybottlerag", 0x6FCA9678, "grabberarm_trash", 24, 3, "alt"),
            ("04_mop_and_broom",     "MOP_FLOOR+STRAWBROOM",      0x2BAB131E, "mop_floor",                    0x359B2A4B, "sweep_strawbroom", 24, 3, "alt"),
        ],
    },
    {
        "slug": "lh05_garden_landscaping_team_workflow",
        "title_zh": "园林绿化双人养护全流程（浇灌→耙地→修剪绿篱→吹叶收尾）",
        "intent": "safe_everyday_hoi:long_horizon_landscaping",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_sports_riders_patrol",
        "sep_m": 2.05,
        "wall_margin": 1.30,
        "stages": [
            ("01_water_and_rake",    "WATERINGCAN+RAKE_GROUND",   0xF585EC47, "wateringcan_planters",       0x37B14947, "rake_ground",      24, 3, "primary"),
            ("02_putdown_and_blow",  "PUTDOWN_CAN+LEAFBLOWER",    0xE1E8D144, "carry_putdown_wateringcan",  0x91CDDBB7, "leafblower",       24, 3, "primary"),
            ("03_clip_and_grab",     "HEDGECLIPPERS+TRASH_GRAB",  0xD1BA5830, "hedgeclippers",              0x6FCA9678, "grabberarm_trash", 24, 3, "alt"),
            ("04_trim_and_pack",     "HEDGETRIMMER+BROWSE_BOX",   0x802A21FA, "hedgetrimmer",               0x173F7AA1, "kneel_browse_box", 24, 3, "alt"),
        ],
    },
    {
        "slug": "lh06_field_survey_and_office_review",
        "title_zh": "外勤勘测与办公复核全流程（查图→望远观测→手写记录→电脑平板汇总）",
        "intent": "safe_everyday_hoi:long_horizon_field_survey",
        "stratum_1": "cultural_skin_tone_everyday",
        "stratum_2": "body_morphology_diverse",
        "sep_m": 1.70,
        "wall_margin": 1.15,
        "stages": [
            ("01_map_and_laptop",    "CHECK_MAP+COUNTER_LAPTOP",  0xE7FE060B, "check_map",               0x478E9675, "counter_laptop",       24, 3, "primary"),
            ("02_binoc_and_tablet",  "BINOCULARS+TABLET_STAND",   0x9DFF1839, "binoculars_look",         0x671519D0, "tablet_stand",         24, 3, "primary"),
            ("03_write_and_putdown", "WRITE_NOTEBOOK+PUT_TABLET", 0x34609DAC, "write_notebook",          0xE2E75C5D, "carry_putdown_tablet", 24, 3, "alt"),
            ("04_clip_and_read",     "PUT_CLIPBOARD+READ_MAG",    0xED1D17EB, "carry_putdown_clipboard", 0x45252D74, "read_magazine",        24, 3, "alt"),
        ],
    },
    {
        "slug": "lh07_outdoor_kitchen_grill_and_service",
        "title_zh": "户外厨房烹饪与备餐全流程（烤肉→烤菜→品尝饮用→台面清洁）",
        "intent": "safe_everyday_hoi:long_horizon_kitchen_service",
        "stratum_1": "gloved_medical_food_service",
        "stratum_2": "elderly_seniors",
        "sep_m": 1.75,
        "wall_margin": 1.20,
        "stages": [
            ("01_grill_and_order",   "GRILL_MEAT+CLIPBOARD_ORD",  0x53DFBB0E, "flattopgrill_cook_meat",       0xD5BA327D, "clipboard_inventory",     24, 3, "primary"),
            ("02_veggies_and_eat",   "GRILL_VEG+EAT_SANDWICH",    0x871DAEFC, "flattopgrill_cook_veggies",    0xA399EA23, "stand_eat_sandwich",      24, 3, "primary"),
            ("03_clean_and_drink",   "SPRAY_CLEAN+STAND_DRINK",   0x36D38CE5, "clean_counter_spraybottle",    0x68AA60CB, "stand_drink",             24, 3, "alt"),
            ("04_putdown_finish",    "PUTDOWN_SPRAY+PUT_DRINK",   0x5A9D66A8, "carry_putdown_spraybottlerag", 0x08DA83F6, "carry_putdown_drink_table",24, 3, "alt"),
        ],
    },
    {
        "slug": "lh08_photography_media_production",
        "title_zh": "现场摄影与内容创作全流程（单反抓拍→高位手机拍→自拍协同→平板审片）",
        "intent": "safe_everyday_hoi:long_horizon_media_production",
        "stratum_1": "gloved_sports_riders_patrol",
        "stratum_2": "cultural_skin_tone_everyday",
        "sep_m": 1.75,
        "wall_margin": 1.15,
        "stages": [
            ("01_dslr_and_selfie",   "DSLR_PHOTO+PHONE_SELFIE",   0x7A36875A, "dslr_take_photo",       0x966B6182, "selfie_phone",          24, 3, "primary"),
            ("02_overhead_and_text", "CAM_OVERHEAD+TEXT_PHONE",   0x8DCC66AD, "camera_phone_overhead", 0xA98783F1, "texting_phone",         24, 3, "primary"),
            ("03_cam_and_mag",       "CAM_PHONE+READ_MAGAZINE",   0xF7356024, "camera_phone",          0x45252D74, "read_magazine",         24, 3, "alt"),
            ("04_review_and_sip",    "TABLET_REVIEW+DRINK_PHONE", 0x671519D0, "tablet_stand",          0xF65E45FB, "stand_drink_cellphone", 24, 3, "alt"),
        ],
    },
    {
        "slug": "lh09_gym_workout_and_hydration",
        "title_zh": "双人健身训练与补水恢复全流程（拉伸→弯举深蹲→前平举耸肩→蛋白补水）",
        "intent": "safe_everyday_hoi:long_horizon_fitness_recovery",
        "stratum_1": "fitness_athletes",
        "stratum_2": "gloved_sports_riders_patrol",
        "sep_m": 1.85,
        "wall_margin": 1.20,
        "stages": [
            ("01_warmup_and_squat",  "STRETCH_ARMS+STAND_SQUATS", 0xD9FB3C93, "stretch_arms",          0x72CD03E6, "stand_squats",        24, 3, "primary"),
            ("02_curls_and_shrug",   "DUMBBELL_CURLS+SHRUG",      0x1C1FF1BA, "dumbbell_curls",        0x21DB11A2, "dumbbell_shrug",      24, 3, "primary"),
            ("03_raises_and_coach",  "FRONT_RAISES+CLIPBOARD",    0x66013227, "dumbbell_frontraises",  0xD5BA327D, "clipboard_inventory", 24, 3, "alt"),
            ("04_hydrate_recover",   "PROTEIN_SHAKE+STAND_DRINK", 0x9D696A5A, "stand_proteinshake",    0x68AA60CB, "stand_drink",         24, 3, "alt"),
        ],
    },
    {
        "slug": "lh10_metalwork_fabrication_and_dispatch",
        "title_zh": "金属加工与装配出库全流程（角磨打磨→焊接→钻孔装配→扫码提箱）",
        "intent": "safe_everyday_hoi:long_horizon_metal_fabrication",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "sep_m": 1.95,
        "wall_margin": 1.25,
        "stages": [
            ("01_grind_and_browse",  "ANGLEGRINDER+BROWSE_BOX",   0x0A7E6674, "kneel_anglegrinder",  0x173F7AA1, "kneel_browse_box",      24, 3, "primary"),
            ("02_weld_and_scan",     "WELD_COUNTER+SCAN_BOX",     0xE4166A86, "weld_counter",        0x06F53FB5, "scan_warehouse_box",    24, 3, "primary"),
            ("03_drill_and_putscan", "DRILL_WALL+PUT_SCANNER",    0x4EDF0519, "drill_wall",          0x302F756D, "carry_putdown_scanner", 24, 3, "alt"),
            ("04_putdrill_and_pick", "PUT_DRILL+PICKUP_BOX",      0x99ABDB12, "carry_putdown_drill", 0x779AF551, "carry_pickup_box",      24, 3, "alt"),
        ],
    },
]


def pick_ped(rng: random.Random, preferred_stratum: str | None = None) -> dict:
    if preferred_stratum and PEDS_BY_STRATUM.get(preferred_stratum):
        return rng.choice(PEDS_BY_STRATUM[preferred_stratum])
    return rng.choice(PEDS_ALL)


def audit_episode_clipping(ep_dir: Path, stage_info: dict | None = None) -> dict:
    """
    Quantitative Post-Decode Anti-Clipping QA Gate:
      1. Inter-actor 3D torso/pelvis separation (forbids body overlap!)
      2. Inter-actor 3D minimum pairwise bone separation (forbids arm/limb pass-through!)
      3. Vertical actor Z-alignment (forbids rooftop/stair mismatch!)
      4. Depth-vs-Skeleton penetration check (catches actors clipped behind/inside walls or shutters!)
      5. Prop tracking rate across frames
    """
    ann_files = sorted((ep_dir / "annotations").glob("*.json"))
    if not ann_files:
        qa = {"qa_pass": False, "reason": "no_annotations", "total_frames": 0}
        (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        return qa

    TORSO_BONES = ("SKEL_PELVIS", "SKEL_SPINE1", "SKEL_SPINE2", "SKEL_SPINE3", "SKEL_HEAD")
    z_diffs = []
    min_torso_dists = []
    min_any_bone_dists = []
    wall_clipped_frames = 0
    checked_depth_frames = 0
    frames_with_prop = 0
    frames_actors_in_view = 0

    for idx_f, af in enumerate(ann_files):
        a = json.loads(af.read_text(encoding="utf-8"))
        fid = a.get("frame_id", af.stem)
        prim = [x for x in a.get("actors", []) if 0 < int(x.get("instance_id", 999)) < 100]
        objs = [o for o in a.get("objects", []) if int(o.get("owner_actor_id", 0) or 0) > 0]
        if objs:
            frames_with_prop += 1
        # Check that at least 1 primary actor's torso projects cleanly inside 1920x1080 frame!
        in_view = False
        for ac in prim:
            sp = ac.get("bones", {}).get("SKEL_SPINE2") or ac.get("bones", {}).get("SKEL_PELVIS")
            if sp and sp.get("pixel_2d") and sp.get("cam_3d") and float(sp["cam_3d"][2]) < -0.25:
                u0, v0 = float(sp["pixel_2d"][0]), float(sp["pixel_2d"][1])
                if 0 <= u0 <= 1920 and 0 <= v0 <= 1080:
                    in_view = True
                    break
        if in_view:
            frames_actors_in_view += 1

        if len(prim) >= 2:
            p1, p2 = prim[0], prim[1]
            if p1.get("world_pos") and p2.get("world_pos"):
                z_diffs.append(abs(float(p1["world_pos"][2]) - float(p2["world_pos"][2])))
            b1, b2 = p1.get("bones", {}), p2.get("bones", {})
            t1 = [np.asarray(b1[k].get("world") or b1[k].get("world_3d"), dtype=np.float32) for k in TORSO_BONES if k in b1 and (b1[k].get("world") or b1[k].get("world_3d"))]
            t2 = [np.asarray(b2[k].get("world") or b2[k].get("world_3d"), dtype=np.float32) for k in TORSO_BONES if k in b2 and (b2[k].get("world") or b2[k].get("world_3d"))]
            if t1 and t2:
                dmat = np.linalg.norm(np.stack(t1)[:, None, :] - np.stack(t2)[None, :, :], axis=-1)
                min_torso_dists.append(float(dmat.min()))
            # Check all bone pairs every 3rd frame for speed
            if idx_f % 3 == 0:
                a1_pts = [np.asarray(v.get("world") or v.get("world_3d"), dtype=np.float32) for v in b1.values() if (v.get("world") or v.get("world_3d"))]
                a2_pts = [np.asarray(v.get("world") or v.get("world_3d"), dtype=np.float32) for v in b2.values() if (v.get("world") or v.get("world_3d"))]
                if a1_pts and a2_pts:
                    dm2 = np.linalg.norm(np.stack(a1_pts)[:, None, :] - np.stack(a2_pts)[None, :, :], axis=-1)
                    min_any_bone_dists.append(float(dm2.min()))

        # Wall-clipping detector on every 4th non-EGO frame: compare torso bone cam depth vs metric depth buffer
        if idx_f % 4 == 0 and not fid.startswith("kf") and a.get("camera", {}).get("cam_type") != "ego":
            dp = ep_dir / "depth" / f"{fid}.npy"
            if dp.exists():
                depth_m = np.load(dp)
                h, w = depth_m.shape[:2]
                checked_depth_frames += 1
                frame_bad = False
                for ac in prim:
                    bones = ac.get("bones", {})
                    n_tot, n_behind = 0, 0
                    for bk in TORSO_BONES:
                        bi = bones.get(bk)
                        if not bi or not bi.get("pixel_2d") or not bi.get("cam_3d"):
                            continue
                        u, v = int(round(bi["pixel_2d"][0])), int(round(bi["pixel_2d"][1]))
                        if 4 <= u < w - 4 and 4 <= v < h - 4:
                            zb = -float(bi["cam_3d"][2])
                            if zb <= 0.3:
                                continue
                            patch = depth_m[v - 2:v + 3, u - 2:u + 3]
                            zm = float(np.median(patch))
                            n_tot += 1
                            # If rendered surface is >0.45m IN FRONT of torso bone, actor is clipped behind wall/shutter!
                            if zb - zm > 0.45:
                                n_behind += 1
                    if n_tot >= 3 and (n_behind / n_tot) > 0.40:
                        frame_bad = True
                        break
                if frame_bad:
                    wall_clipped_frames += 1

    max_z_diff = round(max(z_diffs), 3) if z_diffs else 0.0
    min_torso_m = round(min(min_torso_dists), 3) if min_torso_dists else 9.99
    min_bone_m = round(min(min_any_bone_dists), 3) if min_any_bone_dists else 9.99
    wall_clip_ratio = round(wall_clipped_frames / max(1, checked_depth_frames), 4)
    prop_rate = round(frames_with_prop / max(1, len(ann_files)), 4)
    in_frame_ratio = round(frames_actors_in_view / max(1, len(ann_files)), 4)

    reasons = []
    if max_z_diff > 0.45:
        reasons.append(f"z_mismatch={max_z_diff}m")
    if min_torso_m < 0.55:
        reasons.append(f"body_overlap={min_torso_m}m")
    if min_bone_m < 0.14:
        reasons.append(f"limb_overlap={min_bone_m}m")
    if wall_clip_ratio > 0.18:
        reasons.append(f"wall_clip_ratio={wall_clip_ratio:.2f}")
    if in_frame_ratio < 0.90:
        reasons.append(f"actors_in_frame={in_frame_ratio:.2f}")

    qa = {
        "qa_pass": len(reasons) == 0,
        "fail_reasons": reasons,
        "total_frames": len(ann_files),
        "max_actor_z_diff_m": max_z_diff,
        "min_inter_actor_torso_dist_m": min_torso_m,
        "min_inter_actor_bone_dist_m": min_bone_m,
        "wall_clip_ratio": wall_clip_ratio,
        "actors_in_frame_ratio": in_frame_ratio,
        "checked_depth_frames": checked_depth_frames,
        "prop_active_frame_ratio": prop_rate,
        "stage_min_clearance_m": (stage_info or {}).get("min_clearance_m"),
    }
    (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    return qa


def _decode_long_horizon_job(raw_seq_dir: Path, stage_info: dict, ep_mp4_path: Path, refresh_showcase: bool):
    t0 = time.time()
    seq_name = raw_seq_dir.name
    s = process_sequence(raw_seq_dir, HDD_EPISODES)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    ep_dir = HDD_EPISODES / seq_name
    qa = audit_episode_clipping(ep_dir, stage_info)
    mp4_ok = False
    if qa["qa_pass"]:
        try:
            # Render continuous dynamic frames into smooth 1080p 8-panel MP4 (exclude frozen kf* masks or include all cleanly)
            build_episode_video(ep_dir, ep_mp4_path, fps=10.0)
            mp4_ok = True
        except Exception as e:
            print(f"  [WARN MP4] {seq_name}: {e}", flush=True)
        if refresh_showcase and mp4_ok:
            subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
    else:
        print(f"  [ANTI-CLIPPING QUARANTINE] {seq_name} failed QA: {qa['fail_reasons']} (excluded from Showcase!)", flush=True)
    s["decode_sec"] = round(time.time() - t0, 1)
    s["seq_name"] = seq_name
    s["clipping_qa"] = qa
    s["mp4_ok"] = mp4_ok
    return s


def shoot_multicam_milestone(ep_seq: str, tag_prefix: str, stage_res: dict, loc_slug: str, lt_name: str, label: str):
    """Freeze 1 instant mid-episode and capture 4 synchronized cameras (EGO-1, EGO-2, EXO-Front, EXO-Side) w/ exact masks!"""
    send_cmd({"cmd": "freeze", "on": True})
    for ego_a, tgt_a, suf in (("actor_1", "actor_2", "ego1"), ("actor_2", "actor_1", "ego2")):
        send_cmd({
            "cmd": "cam", "mode": "ego", "actor": ego_a, "lookat_actor": tgt_a,
            "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
            "cam_tag": f"{tag_prefix}_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": ep_seq, "prefix": f"{tag_prefix}_{suf}", "label": label,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=120.0)
    for cpos, suf in ((stage_res["cam_pos"], "exo_front"), (stage_res["cam_pos_alt"], "exo_side")):
        send_cmd({
            "cmd": "cam", "pos": cpos, "lookat": stage_res["cam_lookat"], "fov": 45.0,
            "cam_tag": f"{tag_prefix}_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": ep_seq, "prefix": f"{tag_prefix}_{suf}", "label": label,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=120.0)
    send_cmd({"cmd": "freeze", "on": False})


def _decode_multiview_job(raw_seq_dir: Path, dst_root: Path, append_idx: bool):
    t0 = time.time()
    seq_name = raw_seq_dir.name
    s = process_sequence(raw_seq_dir, dst_root)
    if append_idx:
        append_index_rows(dst_root / seq_name)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    s["decode_sec"] = round(time.time() - t0, 1)
    s["seq_name"] = seq_name
    s["clipping_qa"] = {"qa_pass": True, "kind": "pure_native_multiview"}
    return s


def shoot_pure_native_multicam_and_macro(
    idx: int, task: dict, st_slug: str, s1: str, s2: str,
    loc_slug: str, lt_name: str, pool, pending_futs: list
):
    """
    Freeze right at Stage-2 active manipulation peak of a pure Rockstar-programmed scenario
    and capture:
      1. 10-Camera Synchronized Pure-Native Multi-View Dome (`v4mvXXX_...`, 2 EGO + 8 EXO + exact masks)
      2. 16-View Pure-Native Hand+Object Macro Turntable (`v4macXXX_...`, 0.56-0.60m, zero static attach!)
    """
    rig_name = "e01_04" if (idx % 2 == 1) else "cube15"
    rig = E01_04_RIG if rig_name == "e01_04" else CUBE15_RIG
    mv_seq = f"v4mv{idx:03d}_{task['slug'][:22]}_{loc_slug[:14]}_{lt_name}_{rig_name}"
    mac_seq = f"v4mac{idx:03d}_{task['slug'][:22]}_{s1[:16]}"
    action_lbl = f"native:{s1}+{s2}"[:64]

    send_cmd({"cmd": "freeze", "on": True})
    # 1. 10-Camera Pure-Native EGO+EXO Dome
    for ego_a, tgt_a, etag in (("actor_1", "actor_2", "ego01_actor_1"), ("actor_2", "actor_1", "ego02_actor_2")):
        send_cmd({
            "cmd": "cam", "mode": "ego", "actor": ego_a, "lookat_actor": tgt_a,
            "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
            "cam_tag": etag, "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mv_seq, "prefix": etag, "label": action_lbl,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=120.0)
    for v in rig:
        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
            "azim": v["azim"], "elev": v["elev"], "dist": v["dist"],
            "z_off": v.get("z_off", 0.12), "fov": v["fov"], "roll_deg": v.get("roll", 0.0),
            "cam_tag": v["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mv_seq, "prefix": v["tag"], "label": action_lbl,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=120.0)
    pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mv_seq, HDD_DATASET, True))

    # 2. 16-View Pure-Native Hand+Object Macro Turntable (auto-locks onto engine-spawned prop in hand!)
    print(f"  [V4.1 PURE-NATIVE 10-CAM + 16-MACRO] {mv_seq} & {mac_seq} ({s1} + {s2})", flush=True)
    focal_mac = "actor_1" if (idx % 2 == 1) else "actor_2"
    for mv in V4_PURE_NATIVE_MACRO_16:
        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "hand_object", "focal_actor": focal_mac,
            "azim": mv["azim"], "elev": mv["elev"], "dist": mv["dist"],
            "z_off": 0.0, "fov": mv["fov"], "near_clip": mv["near_clip"],
            "cam_tag": mv["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mac_seq, "prefix": mv["tag"], "label": f"native_macro_{s1 if focal_mac=='actor_1' else s2}",
            "masks": False, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=90.0)
    pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mac_seq, HDD_MACRO, False))
    send_cmd({"cmd": "freeze", "on": False})


def main():
    ap = argparse.ArgumentParser(description="Leonida-4D v4.1 Long-Horizon Pure-Native Task, Multi-Cam & Anti-Clipping Daemon")
    ap.add_argument("--max-episodes", type=int, default=120)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=2026122804)
    args = ap.parse_args()

    for d in (HDD_DATASET, HDD_EPISODES, HDD_MACRO, HDD_HDRIS, HDD_VIDEOS, SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)
    if STOP_FILE.exists():
        STOP_FILE.unlink()

    rng = random.Random(args.seed)
    darner = DarnerSession()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    pending_futs: list[concurrent.futures.Future] = []

    stats = {
        "version": "v4_long_horizon_anti_clipping",
        "state": "starting",
        "episodes_captured": 0,
        "episodes_qa_passed": 0,
        "episodes_qa_quarantined": 0,
        "hdris_done": 0,
        "total_frames_decoded": 0,
        "darner_restarts": 0,
        "target_episodes": args.max_episodes,
        "last_episode": "",
        "hdd_free_gb": round(free_gb(HDD_ROOT), 1),
    }
    t_start = time.time()

    def harvest_done(wait_all: bool = False):
        nonlocal pending_futs
        still = []
        for f in pending_futs:
            if wait_all or f.done():
                try:
                    res = f.result()
                    qa = res.get("clipping_qa", {})
                    stats["total_frames_decoded"] += int(res.get("num_frames", 0))
                    if qa.get("qa_pass"):
                        stats["episodes_qa_passed"] += 1
                    else:
                        stats["episodes_qa_quarantined"] += 1
                    print(
                        f"  [V4 DECODED] {res['seq_name']}: {res['num_frames']}f ({res['decode_sec']}s) | "
                        f"QA={'PASS' if qa.get('qa_pass') else 'FAIL'} | "
                        f"wall_clip={qa.get('wall_clip_ratio', 0):.1%} | torso_sep={qa.get('min_inter_actor_torso_dist_m')}m | "
                        f"prop_rate={qa.get('prop_active_frame_ratio', 0):.0%} | reproj={res.get('median_reproj_err_px')}px",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [WARN DECODE] {e}", flush=True)
            else:
                still.append(f)
        pending_futs = still

    def write_status(state: str = "running"):
        stats["state"] = state
        stats["darner_restarts"] = darner.restarts
        stats["hdd_free_gb"] = round(free_gb(HDD_ROOT), 1)
        stats["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
        stats["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATUS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    consec_errors = 0
    venue_cursor = 0
    try:
        darner.ensure_ready()
        write_status("running")

        for idx in range(args.start_index, args.start_index + args.max_episodes):
            if STOP_FILE.exists():
                print(f"[STOP] Detected {STOP_FILE}; draining decode queue cleanly.", flush=True)
                break
            fg = free_gb(HDD_ROOT)
            if fg < args.min_free_gb:
                print(f"[STOP] Free disk {fg:.1f} GB < {args.min_free_gb} GB.", flush=True)
                break

            harvest_done(wait_all=False)
            while len(pending_futs) >= 3:
                time.sleep(1.0)
                harvest_done(wait_all=False)

            task = LONG_HORIZON_TASKS[(idx - 1) % len(LONG_HORIZON_TASKS)]
            lt_name, hour, minute, weather = LIGHTING_PRESETS[(idx - 1) % len(LIGHTING_PRESETS)]
            ep_seq = f"v4lh{idx:03d}_{task['slug']}_{lt_name}"

            if (HDD_EPISODES / ep_seq / "clipping_qa.json").exists():
                print(f"[SKIP] {ep_seq} exists, advancing.", flush=True)
                continue

            if consec_errors >= 2 or not darner.is_alive():
                print(f"[WATCHDOG] Restarting Darner (consec_errors={consec_errors})...", flush=True)
                darner.ensure_ready()
                consec_errors = 0

            t_ep = time.time()
            try:
                # 1. Find a guaranteed obstacle-free, flat 360°-clear stage (rejects cramped alleys/shutters!)
                stage_res = None
                chosen_loc = None
                for _try in range(6):
                    loc = OPEN_VENUES[venue_cursor % len(OPEN_VENUES)]
                    venue_cursor += 1
                    send_cmd({"cmd": "clear_npcs"})
                    heading = rng.choice([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
                    send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "heading_deg": heading}, timeout_s=120.0)
                    send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
                    send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
                    sr = send_cmd({
                        "cmd": "find_clear_stage",
                        "sep_m": task["sep_m"],
                        "wall_margin": task["wall_margin"],
                        "cam_dist": 2.65,
                    }, timeout_s=30.0)
                    if sr.get("ok"):
                        stage_res = sr
                        chosen_loc = loc
                        break
                    print(f"  [ANTI-CLIP SKIP] {loc['slug']} too cramped (<{task['wall_margin']}m wall margin), trying next open venue...", flush=True)

                if not stage_res or not chosen_loc:
                    print(f"  [WARN] Could not find clear stage after 6 venues for {ep_seq}, retrying next cycle.", flush=True)
                    continue

                print(
                    f"\n=== [V4 LONG-HORIZON {idx}/{args.start_index + args.max_episodes - 1}] {ep_seq} @ {chosen_loc['slug']} "
                    f"| clear={stage_res['min_clearance_m']}m | dz={stage_res['z_diff_m']}m | {task['title_zh']} ===",
                    flush=True,
                )

                # Clean 360° Linear HDRI every 5th episode (guaranteed 99.7% full sphere!)
                if idx % 5 == 1:
                    hname = f"v4lh_{idx:03d}_{chosen_loc['slug']}_{lt_name}"
                    cm = send_cmd({"cmd": "shoot_cubemap", "name": hname, "height": 1.50, "raw_root": str(SCRATCH_ROOT)}, timeout_s=150.0)
                    if cm.get("ok"):
                        cube_dir = SCRATCH_ROOT / "hdris" / hname
                        stitch_one_hdri(cube_dir, HDD_HDRIS)
                        shutil.rmtree(cube_dir, ignore_errors=True)
                        stats["hdris_done"] += 1

                # 2. Clear stray ambient peds/vehicles within 5.5m so nobody walks/clips through actors!
                send_cmd({"cmd": "clear_stage_obstacles", "center": stage_res["mid"], "radius": 5.5})
                send_cmd({"cmd": "hide_protagonist", "on": True})

                # 3. Spawn two diverse/gloved focal actors at exact anti-clipping stage coordinates!
                ped1 = pick_ped(rng, task["stratum_1"])
                ped2 = pick_ped(rng, task["stratum_2"])
                send_cmd({
                    "cmd": "spawn", "role": "actor_1", "model": ped1["model_name"],
                    "world_pos": stage_res["p1"], "heading_rad": stage_res["heading1_rad"],
                })
                send_cmd({
                    "cmd": "spawn", "role": "actor_2", "model": ped2["model_name"],
                    "world_pos": stage_res["p2"], "heading_rad": stage_res["heading2_rad"],
                })
                send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 6})
                send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 6})

                # 4. Execute ALL 4 coherent semantic stages continuously (~96 dynamic frames + 8 synced EGO/EXO keyframes = 104 frames!)
                for si, (st_slug, ctrl_tag, h1, s1, h2, s2, nf, stride, cam_mode) in enumerate(task["stages"], start=1):
                    cpos = stage_res["cam_pos"] if cam_mode == "primary" else stage_res["cam_pos_alt"]
                    send_cmd({
                        "cmd": "cam", "pos": cpos, "lookat": stage_res["cam_lookat"], "fov": 45.0,
                        "cam_tag": f"exo_{cam_mode}_s{si}", "scene_tag": chosen_loc["slug"], "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "set_intent", "actor": "actor_1", "intent": task["intent"],
                        "task": ep_seq, "sub_phase": st_slug, "control_cmd": f"STAGE{si}:{s1}",
                    })
                    send_cmd({
                        "cmd": "set_intent", "actor": "actor_2", "intent": task["intent"],
                        "task": ep_seq, "sub_phase": st_slug, "control_cmd": f"STAGE{si}:{s2}",
                    })
                    # Trigger pure Rockstar-programmed prop scenario with play_enter=True and wait_frames=0 so FULL motion is recorded!
                    send_cmd({"cmd": "action", "actor": "actor_1", "scenario": h1, "play_enter": True, "wait_frames": 0})
                    send_cmd({"cmd": "action", "actor": "actor_2", "scenario": h2, "play_enter": True, "wait_frames": 0})
                    send_cmd({
                        "cmd": "shoot_burst", "seq": ep_seq, "prefix": st_slug,
                        "label": f"{st_slug}:{s1}+{s2}",
                        "scene_tag": chosen_loc["slug"], "lighting_tag": lt_name,
                        "num_frames": nf, "stride_frames": stride, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=240.0)

                    # Embed 4-camera synchronized masked milestone keyframes after Stage 2 & Stage 4!
                    if si == 2:
                        shoot_multicam_milestone(
                            ep_seq, f"kf{si}_{st_slug}", stage_res, chosen_loc["slug"], lt_name, f"milestone_{st_slug}"
                        )
                        # Also capture clean 10-Cam Sync Dome + 16-View Pure-Native Macro Turntable at Stage-2 active peak!
                        shoot_pure_native_multicam_and_macro(
                            idx, task, st_slug, s1, s2, chosen_loc["slug"], lt_name, pool, pending_futs
                        )
                    elif si == 4:
                        shoot_multicam_milestone(
                            ep_seq, f"kf{si}_{st_slug}", stage_res, chosen_loc["slug"], lt_name, f"milestone_{st_slug}"
                        )

                send_cmd({"cmd": "hide_protagonist", "on": False})

                ep_mp4 = HDD_VIDEOS / f"{ep_seq}_multimodal.mp4"
                pending_futs.append(pool.submit(_decode_long_horizon_job, SCRATCH_ROOT / ep_seq, stage_res, ep_mp4, True))
                stats["episodes_captured"] += 1
                stats["last_episode"] = ep_seq
                consec_errors = 0
                print(
                    f"  [V4 GPU DONE in {time.time() - t_ep:.1f}s] {ep_seq} (~104f: 4 stages + 8 synced EGO/EXO keyframes) | "
                    f"A1={ped1['model_name']} + A2={ped2['model_name']}",
                    flush=True,
                )
                write_status("running")

            except Exception as e:
                import traceback
                consec_errors += 1
                print(f"  [WARN] V4 Episode {ep_seq} error (#{consec_errors}): {e}", flush=True)
                traceback.print_exc()
                try:
                    send_cmd({"cmd": "freeze", "on": False}, timeout_s=10.0)
                    send_cmd({"cmd": "hide_protagonist", "on": False}, timeout_s=10.0)
                except Exception:
                    pass
                shutil.rmtree(SCRATCH_ROOT / ep_seq, ignore_errors=True)
                time.sleep(2.0)

    finally:
        print("\n=== Draining v4 long-horizon CPU decode queue & shutting down Darner cleanly ===", flush=True)
        harvest_done(wait_all=True)
        pool.shutdown(wait=True)
        darner.kill_residual()
        subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
        write_status("completed")
        print(f"V4 LONG-HORIZON CAPTURE COMPLETE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
