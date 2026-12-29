#!/usr/bin/env python3
r"""
Leonida-4D v5.0 Living-World, Shared-Anchor & Natural Crowd Capture Engine (Routes A + B).

Directly eliminates empty-concrete face-to-face staging by alternating across FIVE
authentic living-world & shared-physical-anchor task families (100% pure Rockstar-authored
animations, native scenarios, vehicle interactions, and living world AI — ZERO static
prop-to-hand ATTACH_ENTITY_TO_ENTITY hacks, ZERO weapons/combat/violence):

  Route A — Living-World & Native World Scenarios (ZERO clearing of ambient city crowds!):
    A1. `living_cluster`:        Hunts genuine Rockstar ambient NPC clusters (2–5 real NPCs
                                 naturally conversing, dining, relaxing, or working on real
                                 map stations). Zero spawning, zero re-tasking!
    A2. `world_scenario_chain`:  Sends actors into REAL Rockstar-placed map furniture/stations
                                 via `TASK_USE_NEAREST_SCENARIO_TO_COORD` (+ chain fallback)
                                 amidst living crowds at cafes, boardwalks, gyms & plazas.
    A3. `street_wander_converse`: Genuine street walk-and-talk (`TASK_WANDER_AND_CONVERSE_WITH_PED`)
                                 strolling through bustling Ocean Beach / Vice Ave / Little Cuba
                                 streets with smooth wall-avoiding dolly camera tracking!

  Route B — Shared Real Physical Anchor (ONE shared real vehicle or real table/workbench/counter):
    B1. `shared_car_team`:       Spawns ONE real everyday vehicle with OPEN HOOD (`door 4`),
                                 positions 3–4 diverse/gloved mechanics & driver around THAT
                                 SAME CAR (driver executes real `TASK_OPEN_VEHICLE_DOOR` /
                                 `TASK_ENTER_VEHICLE` / `TASK_LEAVE_ANY_VEHICLE`, mechanics
                                 work directly over the open engine bay + fenders!).
    B2. `shared_table_team`:     Spawns ONE real physical workbench / cafe counter / patio table
                                 right at stage center (grounded & frozen), positions 3–4 actors
                                 tightly along the tabletop edges facing directly across the
                                 SAME real surface (spraying/wiping, laptop/POS, welding/parts,
                                 paying & eating/drinking across the shared tabletop!).

Every episode records:
  - 96–112 continuous live frames (14 G-Buffer modalities + 58-joint 3D skeletons + 6-DoF objects/vehicles)
  - 4 embedded synchronized mid-episode EGO/EXO masked keyframes
  - Synchronized 10-Camera `2xEGO + 8xEXO` Multi-View Dome (`v5mvXXX_...`)
  - 16-View `<0.25 mm/px` Pure-Native Hand+Object Macro Turntable (`v5macXXX_...`, on prop-active families)
  - Periodic 360° float32 Linear HDRI (`v5_hdri_XXX_...`)

Graceful stop: create D:\GTA6-MV-Bench\STOP_CAPTURE.txt anytime.
"""
import argparse
import concurrent.futures
import json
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
from run_long_horizon_capture import V4_PURE_NATIVE_MACRO_16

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
STATUS_FILE = HDD_ROOT / "v50_living_anchor_status.json"

CAT = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
PEDS_ALL = CAT["ped_catalog"]
PEDS_BY_STRATUM: dict[str, list[dict]] = {}
for _p in PEDS_ALL:
    PEDS_BY_STRATUM.setdefault(_p["stratum"], []).append(_p)

LOCATIONS_70 = CAT["expanded_locations"]
LOC_BY_SLUG: dict[str, dict] = {l["slug"]: l for l in LOCATIONS_70}

SCEN_HASH: dict[str, int] = {
    s["slug"]: int(s["hash_int"])
    for s in CAT["collaborative_tasks_and_animations"]["verified_prop_spawning_scenarios"]
}

_GESTURES_RAW = CAT["collaborative_tasks_and_animations"]["verified_standing_gestures"]
MALE_GESTURE_DICT = _GESTURES_RAW["male_standing"]["dict"]
FEMALE_GESTURE_DICT = _GESTURES_RAW["female_standing"]["dict"]
GESTURE_MAP = {
    "greet":   {"M": (MALE_GESTURE_DICT, "m_pos_greet_frontmid_r_001"), "F": (FEMALE_GESTURE_DICT, "f_pos_greet_frontmid_r_001")},
    "point":   {"M": (MALE_GESTURE_DICT, "m_pos_point_frontmid_r_001"), "F": (FEMALE_GESTURE_DICT, "f_desp_point_frontmid_lr_002")},
    "callout": {"M": (MALE_GESTURE_DICT, "m_pos_callout_fronthigh_r_001"), "F": (FEMALE_GESTURE_DICT, "f_callout_frontmid_r_001")},
    "cheer":   {"M": (MALE_GESTURE_DICT, "m_pos_cheer_frontmid_lr_001"), "F": (FEMALE_GESTURE_DICT, "f_cheer_punct_frontmid_r_001")},
}

# Verified bustling Leonida venues for Route A (Living World Crowds, World Scenarios, Street Walk-and-Talk)
LIVING_CROWD_VENUES = [
    "vice_boardwalk", "vice_surf_mart", "cafe_promenade_bistro", "vice_ayoka_ave",
    "vice_acpc_plaza", "cafe_orquidea", "cafe_robusta_coffee", "vice_albany_strip",
    "vice_alpha_sports", "plaza_fenestra", "plaza_new_quay", "hotel_banner_spa",
    "downtown_arcadia", "downtown_glitters", "littlecuba_cafe", "littlecuba_zolas",
    "market_blessed", "mall_shady_grove", "dock_harrison_harbor", "vice_ajax_gym",
]

WORLD_SCENARIO_VENUES = [
    "cafe_promenade_bistro", "vice_boardwalk", "vice_surf_mart", "cafe_orquidea",
    "cafe_robusta_coffee", "vice_acpc_plaza", "plaza_new_quay", "vice_ajax_gym",
    "downtown_arcadia", "littlecuba_cafe", "market_blessed", "hotel_banner_spa",
    "dock_harrison_harbor", "vice_ayoka_ave", "mall_shady_grove",
]

STREET_WALK_VENUES = [
    "vice_boardwalk", "vice_ayoka_ave", "vice_surf_mart", "vice_albany_strip",
    "vice_acpc_plaza", "cafe_promenade_bistro", "vice_aural_corner", "downtown_arcadia",
    "plaza_fenestra", "littlecuba_zolas", "littlecuba_cafe", "dock_harrison_harbor",
]

# Route B1: Shared Open-Hood Vehicle Anchor Scenarios (verified everyday GTA VI models in ViceLua.asi)
CAR_TEAM_RECIPES = [
    {
        "slug": "b1_openhood_sedan_repair",
        "title_zh": "实车开盖联合检修（引擎舱技师+主驾开门上车测试+侧翼平板记录+车主对接）",
        "intent": "safe_everyday_hoi:shared_car_openhood_team_repair",
        "vehicles": ["stanier", "buffalo", "sultan", "dominator", "primo", "intruder"],
        "venues": [
            "workshop_ziggys_auto", "workshop_vice_customs", "workshop_janjaks_garage",
            "workshop_nova_auto", "vice_acpc_plaza", "plaza_fenestra", "warehouse_ac_ambrosia",
            "airport_vcia_hangar", "vice_boardwalk", "dock_harrison_harbor",
        ],
        "strata": [
            "gloved_trades_industrial", "cultural_skin_tone_everyday",
            "gloved_trades_industrial", "body_morphology_diverse",
        ],
        "stage1_scens": {"actor_1": "repair_generator", "actor_3": "clipboard_inventory", "actor_4": "texting_phone"},
        "stage2_scens": {"actor_1": "clean_carpart_bench", "actor_3": "tablet_stand", "actor_4": "pay_terminal_phone"},
        "stage3_scens": {"actor_1": "inspect_car_undercarriage", "actor_2": "stand_drink", "actor_3": "write_notebook", "actor_4": "stand_drink_cellphone"},
    },
    {
        "slug": "b1_pickup_truck_service_crew",
        "title_zh": "皮卡/SUV 开盖引擎排障与工具箱协作（技师开盖拆检+司机入舱试机+助手工具配合）",
        "intent": "safe_everyday_hoi:shared_pickup_engine_service_crew",
        "vehicles": ["bison", "bobcatxl", "granger", "yosemite", "dubsta", "mesa"],
        "venues": [
            "workshop_buddys_scrap", "workshop_ziggys_auto", "workshop_samuels_carpentry",
            "construction_hoopla", "warehouse_ac_ambrosia", "dock_port_vc_terminal",
            "workshop_brooks_boatworks", "rural_ambrosia_farms", "plaza_new_quay",
        ],
        "strata": [
            "gloved_trades_industrial", "body_morphology_diverse",
            "gloved_trades_industrial", "elderly_seniors",
        ],
        "stage1_scens": {"actor_1": "clean_carpart_bench", "actor_3": "drill_wall", "actor_4": "clipboard_inventory"},
        "stage2_scens": {"actor_1": "repair_generator", "actor_3": "carry_pickup_box", "actor_4": "tablet_stand"},
        "stage3_scens": {"actor_1": "kneel_hammer_ground", "actor_2": "check_map", "actor_3": "carry_putdown_drill", "actor_4": "write_notebook"},
    },
    {
        "slug": "b1_delivery_van_roadside_check",
        "title_zh": "厢式货车/MPV 路侧引擎巡检与派送核单（开盖检查+司机上下车+扫码核箱）",
        "intent": "safe_everyday_hoi:shared_van_roadside_inspection_dispatch",
        "vehicles": ["rumpo", "speedo", "burrito", "minivan", "rebel", "emperor"],
        "venues": [
            "warehouse_cs_shipping", "warehouse_ac_ambrosia", "market_cane_grocery",
            "vice_surf_mart", "dock_harrison_harbor", "plaza_fenestra",
            "downtown_arcadia", "airport_vcia_terminal", "workshop_nova_auto",
        ],
        "strata": [
            "gloved_trades_industrial", "gloved_trades_industrial",
            "cultural_skin_tone_everyday", "fitness_athletes",
        ],
        "stage1_scens": {"actor_1": "repair_generator", "actor_3": "scan_warehouse_box", "actor_4": "clipboard_inventory"},
        "stage2_scens": {"actor_1": "clean_carpart_bench", "actor_3": "carry_pickup_box", "actor_4": "pay_terminal_phone"},
        "stage3_scens": {"actor_1": "write_notebook", "actor_2": "tablet_stand", "actor_3": "carry_putdown_box", "actor_4": "stand_drink"},
    },
]

# Route B2: Shared Real Physical Table / Workbench / Cafe Counter Anchor Scenarios
TABLE_TEAM_RECIPES = [
    {
        "slug": "b2_cafe_counter_service_team",
        "title_zh": "实景咖啡吧台四人协作（吧台同桌喷擦/电脑点单+对面顾客手机支付/饮品三明治）",
        "intent": "safe_everyday_hoi:shared_cafe_counter_service_and_dining",
        "furniture": ["prop_am_counter_cafe_02a", "prop_am_table_metalpatio_01a", "prop_am_table_dining_01a"],
        "venues": [
            "cafe_promenade_bistro", "cafe_orquidea", "cafe_robusta_coffee",
            "vice_boardwalk", "vice_surf_mart", "plaza_new_quay",
            "hotel_banner_spa", "vice_acpc_plaza", "littlecuba_cafe",
        ],
        "strata": [
            "gloved_medical_food_service", "gloved_medical_food_service",
            "cultural_skin_tone_everyday", "elderly_seniors",
        ],
        "stages": [
            {"slug": "01_wipe_pos_order", "nf": 34, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "clean_counter_spraybottle", "actor_2": "counter_laptop",
                       "actor_3": "pay_terminal_phone", "actor_4": "texting_phone"}},
            {"slug": "02_serve_drink_eat", "nf": 34, "stride": 3, "cam": "alt",
             "scens": {"actor_1": "carry_putdown_drink_table", "actor_2": "tablet_stand",
                       "actor_3": "stand_drink_cellphone", "actor_4": "stand_eat_sandwich"}},
            {"slug": "03_table_tidy_chat", "nf": 30, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "clean_table_spraybottle", "actor_2": "write_notebook",
                       "actor_3": "stand_drink", "actor_4": "read_magazine"}},
        ],
    },
    {
        "slug": "b2_workshop_workbench_crew",
        "title_zh": "实景木工/机修工作台四人联合作业（同台零件清洁/焊接/钻孔/平板质检）",
        "intent": "safe_everyday_hoi:shared_workbench_4p_fabrication_crew",
        "furniture": ["prop_am_workbench_wood_01a", "prop_am_workbench_metal_01a", "prop_am_tool_bench_01a"],
        "venues": [
            "workshop_samuels_carpentry", "workshop_ziggys_auto", "workshop_vice_customs",
            "workshop_janjaks_garage", "workshop_brooks_boatworks", "construction_hoopla",
            "warehouse_ac_ambrosia", "airport_vcia_hangar",
        ],
        "strata": [
            "gloved_trades_industrial", "gloved_trades_industrial",
            "body_morphology_diverse", "gloved_trades_industrial",
        ],
        "stages": [
            {"slug": "01_parts_weld_log", "nf": 34, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "clean_carpart_bench", "actor_2": "weld_counter",
                       "actor_3": "clipboard_inventory", "actor_4": "carry_pickup_box"}},
            {"slug": "02_drill_hammer_tab", "nf": 34, "stride": 3, "cam": "alt",
             "scens": {"actor_1": "drill_wall", "actor_2": "hammer_wall",
                       "actor_3": "tablet_stand", "actor_4": "clean_carpart_bench"}},
            {"slug": "03_putdown_inspect", "nf": 30, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "carry_putdown_drill", "actor_2": "carry_putdown_hammer",
                       "actor_3": "write_notebook", "actor_4": "scan_warehouse_box"}},
        ],
    },
    {
        "slug": "b2_market_checkout_counter",
        "title_zh": "实景集市收银台四人交易协作（扫码验箱/平板登记+顾客挑货/手机扫码付款）",
        "intent": "safe_everyday_hoi:shared_market_counter_checkout_team",
        "furniture": ["prop_am_cash_counter_01a", "prop_am_counter_cafe_02a", "prop_am_table_plastic_folding_01a"],
        "venues": [
            "vice_surf_mart", "market_blessed", "market_cane_grocery",
            "littlecuba_thrift", "littlecuba_zolas", "mall_shady_grove",
            "plaza_fenestra", "dock_harrison_harbor",
        ],
        "strata": [
            "gloved_trades_industrial", "gloved_medical_food_service",
            "cultural_skin_tone_everyday", "fitness_athletes",
        ],
        "stages": [
            {"slug": "01_scan_browse_pay", "nf": 34, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "scan_warehouse_box", "actor_2": "counter_laptop",
                       "actor_3": "pay_terminal_phone", "actor_4": "check_map"}},
            {"slug": "02_pack_tablet_drink", "nf": 34, "stride": 3, "cam": "alt",
             "scens": {"actor_1": "carry_pickup_box", "actor_2": "tablet_stand",
                       "actor_3": "stand_drink_cellphone", "actor_4": "kneel_browse_box"}},
            {"slug": "03_handover_clean", "nf": 30, "stride": 3, "cam": "primary",
             "scens": {"actor_1": "carry_putdown_box", "actor_2": "clean_counter_spraybottle",
                       "actor_3": "stand_eat_sandwich", "actor_4": "carry_pickup_box"}},
        ],
    },
]

ALL_FAMILIES = [
    "living_cluster",
    "shared_car_team",
    "shared_table_team",
    "street_wander_converse",
    "world_scenario_chain",
]


def pick_ped(rng: random.Random, preferred_stratum: str | None = None, exclude_models: set[str] | None = None) -> dict:
    pool = PEDS_BY_STRATUM.get(preferred_stratum or "", []) or PEDS_ALL
    if exclude_models:
        filtered = [p for p in pool if p["model_name"] not in exclude_models]
        if filtered:
            pool = filtered
    return rng.choice(pool)


def gesture_for_ped(ped: dict, gesture_key: str) -> tuple[str, str]:
    sex = "F" if str(ped.get("sex", "M")).upper() == "F" else "M"
    return GESTURE_MAP[gesture_key][sex]


def station_xyz(st: dict) -> list[float]:
    return [float(st["x"]), float(st["y"]), float(st["z"])]


def rotated_venues(slugs: list[str], cursor: int) -> list[dict]:
    locs = [LOC_BY_SLUG[s] for s in slugs if s in LOC_BY_SLUG]
    if not locs:
        locs = list(LOCATIONS_70)
    shift = cursor % len(locs)
    return locs[shift:] + locs[:shift]


def audit_v50_episode(
    ep_dir: Path,
    family: str,
    meta_extra: dict | None = None,
) -> dict:
    """
    Family-aware quantitative QA gate for v5.0 episodes:
      - Checks upper-body visibility (SKEL_SPINE3/NECK0/HEAD) for wall-clipping when a real
        shared car or real physical table/counter intentionally sits in front of the waist/legs!
      - Allows natural sitting vs standing Z differences in `living_cluster` and `shared_car_team`
        (when driver sits inside the real vehicle!).
      - Verifies actors-in-frame, non-overlapping torsos, and live motion/object richness.
    """
    ann_files = sorted((ep_dir / "annotations").glob("*.json"))
    if not ann_files:
        qa = {"qa_pass": False, "reason": "no_annotations", "total_frames": 0, "family": family}
        (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        return qa

    TORSO_BONES = ("SKEL_PELVIS", "SKEL_SPINE1", "SKEL_SPINE2", "SKEL_SPINE3", "SKEL_HEAD")
    UPPER_BONES = ("SKEL_SPINE2", "SKEL_SPINE3", "SKEL_NECK0", "SKEL_NECK1", "SKEL_HEAD")
    depth_check_bones = UPPER_BONES if family in ("shared_car_team", "shared_table_team", "living_cluster") else TORSO_BONES

    z_diffs: list[float] = []
    min_torso_dists: list[float] = []
    wall_clipped_frames = 0
    checked_depth_frames = 0
    frames_actors_in_view = 0
    frames_with_objects = 0
    max_primary_actors = 0
    actor_trajs: dict[int, list[np.ndarray]] = {}

    for idx_f, af in enumerate(ann_files):
        a = json.loads(af.read_text(encoding="utf-8"))
        fid = a.get("frame_id", af.stem)
        prim = [x for x in a.get("actors", []) if 0 < int(x.get("instance_id", 999)) < 100]
        max_primary_actors = max(max_primary_actors, len(prim))
        if a.get("objects"):
            frames_with_objects += 1

        is_ego = (a.get("camera", {}).get("cam_type") == "ego") or ("_ego" in fid)
        n_in_view = 0
        for ac in prim:
            cid = int(ac.get("instance_id", 0))
            if ac.get("world_pos"):
                actor_trajs.setdefault(cid, []).append(np.asarray(ac["world_pos"], dtype=np.float32))
            bmap = ac.get("bones") if isinstance(ac.get("bones"), dict) else {}
            sp = bmap.get("SKEL_SPINE3") or bmap.get("SKEL_SPINE2") or bmap.get("SKEL_HEAD")
            if sp and sp.get("pixel_2d") and sp.get("cam_3d") and float(sp["cam_3d"][2]) < -0.25:
                u0, v0 = float(sp["pixel_2d"][0]), float(sp["pixel_2d"][1])
                if 0.0 <= u0 <= 1920.0 and 0.0 <= v0 <= 1080.0:
                    n_in_view += 1

        req_in_view = 1 if (is_ego or len(prim) <= 1) else min(2, len(prim))
        if n_in_view >= req_in_view:
            frames_actors_in_view += 1

        if len(prim) >= 2:
            torso_pts = []
            for ac in prim:
                bmap = ac.get("bones") if isinstance(ac.get("bones"), dict) else {}
                tpts = [
                    np.asarray(bmap[k].get("world") or bmap[k].get("world_3d"), dtype=np.float32)
                    for k in TORSO_BONES
                    if k in bmap and (bmap[k].get("world") or bmap[k].get("world_3d"))
                ]
                torso_pts.append(np.stack(tpts) if tpts else None)
            for i in range(len(prim)):
                for j in range(i + 1, len(prim)):
                    pi, pj = prim[i], prim[j]
                    if pi.get("world_pos") and pj.get("world_pos"):
                        z_diffs.append(abs(float(pi["world_pos"][2]) - float(pj["world_pos"][2])))
                    ti, tj = torso_pts[i], torso_pts[j]
                    if ti is not None and tj is not None:
                        dmat = np.linalg.norm(ti[:, None, :] - tj[None, :, :], axis=-1)
                        min_torso_dists.append(float(dmat.min()))

        if idx_f % 4 == 0 and not fid.startswith("kf") and not is_ego:
            dp = ep_dir / "depth" / f"{fid}.npy"
            if dp.exists():
                depth_m = np.load(dp)
                h_im, w_im = depth_m.shape[:2]
                checked_depth_frames += 1
                n_bad_actors = 0
                n_checked_actors = 0
                for ac in prim:
                    bones = ac.get("bones") if isinstance(ac.get("bones"), dict) else {}
                    n_tot, n_behind = 0, 0
                    for bk in depth_check_bones:
                        bi = bones.get(bk)
                        if not bi or not bi.get("pixel_2d") or not bi.get("cam_3d"):
                            continue
                        u, v = int(round(bi["pixel_2d"][0])), int(round(bi["pixel_2d"][1]))
                        if 4 <= u < w_im - 4 and 4 <= v < h_im - 4:
                            zb = -float(bi["cam_3d"][2])
                            if zb <= 0.3:
                                continue
                            zm = float(np.median(depth_m[v - 2:v + 3, u - 2:u + 3]))
                            n_tot += 1
                            if zb - zm > 0.55:
                                n_behind += 1
                    if n_tot >= 2:
                        n_checked_actors += 1
                        if (n_behind / n_tot) > 0.60:
                            n_bad_actors += 1
                # Flag frame clipped only if majority of checked actors are behind a wall
                if n_checked_actors > 0 and (n_bad_actors / n_checked_actors) > 0.50:
                    wall_clipped_frames += 1

    max_disp_m = 0.0
    for pts in actor_trajs.values():
        if len(pts) >= 2:
            arr = np.stack(pts)
            d = float(np.linalg.norm(arr[-1, :2] - arr[0, :2]))
            max_disp_m = max(max_disp_m, d)

    max_z_diff = round(max(z_diffs), 3) if z_diffs else 0.0
    min_torso_m = round(min(min_torso_dists), 3) if min_torso_dists else 9.99
    wall_clip_ratio = round(wall_clipped_frames / max(1, checked_depth_frames), 4)
    in_frame_ratio = round(frames_actors_in_view / max(1, len(ann_files)), 4)
    obj_ratio = round(frames_with_objects / max(1, len(ann_files)), 4)

    reasons = []
    z_lim = 1.25 if family in ("living_cluster", "shared_car_team", "world_scenario_chain") else 0.55
    sep_lim = 0.35 if family in ("living_cluster", "street_wander_converse", "world_scenario_chain") else 0.45
    wall_lim = 0.28 if family in ("living_cluster", "shared_car_team", "street_wander_converse") else 0.22
    if max_z_diff > z_lim:
        reasons.append(f"z_mismatch={max_z_diff}m>{z_lim}m")
    if min_torso_m < sep_lim:
        reasons.append(f"body_overlap={min_torso_m}m<{sep_lim}m")
    if wall_clip_ratio > wall_lim:
        reasons.append(f"wall_clip_ratio={wall_clip_ratio:.2f}")
    if in_frame_ratio < 0.78:
        reasons.append(f"actors_in_frame={in_frame_ratio:.2f}")
    if family == "street_wander_converse" and max_disp_m < 1.5:
        reasons.append(f"insufficient_street_walk={max_disp_m:.2f}m")

    qa = {
        "qa_pass": len(reasons) == 0,
        "fail_reasons": reasons,
        "version": "v5.0",
        "family": family,
        "max_primary_actors": max_primary_actors,
        "total_frames": len(ann_files),
        "max_actor_z_diff_m": max_z_diff,
        "min_inter_actor_torso_dist_m": min_torso_m,
        "wall_clip_ratio": wall_clip_ratio,
        "actors_in_frame_ratio": in_frame_ratio,
        "object_anchor_frame_ratio": obj_ratio,
        "max_actor_xy_travel_m": round(max_disp_m, 2),
        "meta_extra": meta_extra or {},
    }
    (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    return qa


def _decode_v50_episode_job(
    raw_seq_dir: Path,
    family: str,
    ep_mp4_path: Path,
    meta_extra: dict,
    refresh_showcase: bool,
):
    t0 = time.time()
    seq_name = raw_seq_dir.name
    s = process_sequence(raw_seq_dir, HDD_EPISODES)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    ep_dir = HDD_EPISODES / seq_name
    qa = audit_v50_episode(ep_dir, family=family, meta_extra=meta_extra)
    mp4_ok = False
    try:
        build_episode_video(ep_dir, ep_mp4_path, fps=10.0)
        mp4_ok = True
    except Exception as e:
        print(f"  [WARN MP4] {seq_name}: {e}", flush=True)
    if refresh_showcase and mp4_ok and qa["qa_pass"]:
        subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
    s["decode_sec"] = round(time.time() - t0, 1)
    s["seq_name"] = seq_name
    s["clipping_qa"] = qa
    s["mp4_ok"] = mp4_ok
    return s


def _decode_multiview_job(raw_seq_dir: Path, dst_root: Path, append_idx: bool):
    t0 = time.time()
    seq_name = raw_seq_dir.name
    s = process_sequence(raw_seq_dir, dst_root)
    if append_idx:
        append_index_rows(dst_root / seq_name)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    s["decode_sec"] = round(time.time() - t0, 1)
    s["seq_name"] = seq_name
    s["clipping_qa"] = {"qa_pass": True, "kind": "v5_multiview"}
    return s


def shoot_sync_milestone_and_dome(
    idx: int,
    ep_seq: str,
    family: str,
    roles: list[str],
    cam_primary: list[float],
    cam_alt: list[float],
    cam_lookat: list[float],
    loc_slug: str,
    lt_name: str,
    action_lbl: str,
    pool,
    pending_futs: list,
    with_macro: bool = False,
    macro_focal_role: str | None = None,
    dist_scale: float = 1.20,
    masks_in_dome: bool = True,
):
    """
    Freeze 1 peak instant and capture:
      1. 4 embedded synchronized milestone frames inside the episode (2xEGO + 2xEXO)
      2. Full 10-camera synchronized 2xEGO + 8xEXO Multi-View Dome (`v5mvXXX_...`)
      3. Optional 16-view pure-native hand+object Macro Turntable (`v5macXXX_...`)
    """
    if not roles:
        return
    ego_a1 = roles[0]
    ego_t1 = roles[1] if len(roles) >= 2 else roles[0]
    ego_a2 = roles[-1] if len(roles) >= 2 else roles[0]
    ego_t2 = roles[0]

    send_cmd({"cmd": "freeze", "on": True})
    try:
        # 1. Embedded 4-cam milestone inside episode
        for ea, ta, suf in ((ego_a1, ego_t1, "ego1"), (ego_a2, ego_t2, "ego2")):
            send_cmd({
                "cmd": "cam", "mode": "ego", "actor": ea, "lookat_actor": ta,
                "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
                "cam_tag": f"kf_peak_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
            })
            send_cmd({
                "cmd": "shoot", "seq": ep_seq, "prefix": f"kf_peak_{suf}", "label": f"kf:{action_lbl[:42]}",
                "masks": masks_in_dome, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=150.0)

        for cpos, suf in ((cam_primary, "exo_front"), (cam_alt, "exo_alt")):
            send_cmd({
                "cmd": "cam", "pos": cpos, "lookat": cam_lookat, "fov": 50.0,
                "cam_tag": f"kf_peak_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
            })
            send_cmd({
                "cmd": "shoot", "seq": ep_seq, "prefix": f"kf_peak_{suf}", "label": f"kf:{action_lbl[:42]}",
                "masks": masks_in_dome, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=150.0)

        # 2. Full 10-cam Synchronized Multi-View Dome (`v5mvXXX_...`)
        rig_name = "e01_04" if (idx % 2 == 1) else "cube15"
        rig = E01_04_RIG if rig_name == "e01_04" else CUBE15_RIG
        mv_seq = f"v5mv{idx:03d}_{family[:16]}_{loc_slug[:14]}_{lt_name}_{rig_name}"

        for ea, ta, etag in ((ego_a1, ego_t1, f"ego01_{ego_a1}"), (ego_a2, ego_t2, f"ego02_{ego_a2}")):
            send_cmd({
                "cmd": "cam", "mode": "ego", "actor": ea, "lookat_actor": ta,
                "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
                "cam_tag": etag, "scene_tag": loc_slug, "lighting_tag": lt_name,
            })
            send_cmd({
                "cmd": "shoot", "seq": mv_seq, "prefix": etag, "label": action_lbl[:64],
                "masks": masks_in_dome, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=150.0)

        center_mode = "group" if len(roles) >= 3 else "duo"
        for v in rig:
            is_close = v.get("center") == "protagonist"
            send_cmd({
                "cmd": "cam", "mode": "orbit",
                "center": "protagonist" if is_close else center_mode,
                "focal_actor": roles[0],
                "azim": v["azim"], "elev": v["elev"],
                "dist": round(v["dist"] * (1.0 if is_close else dist_scale), 2),
                "z_off": v.get("z_off", 0.12), "fov": v["fov"], "roll_deg": v.get("roll", 0.0),
                "cam_tag": v["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
            })
            send_cmd({
                "cmd": "shoot", "seq": mv_seq, "prefix": v["tag"], "label": action_lbl[:64],
                "masks": masks_in_dome, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=150.0)
        pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mv_seq, HDD_DATASET, True))

        # 3. Optional 16-View Hand+Object Macro Turntable (`v5macXXX_...`)
        if with_macro and macro_focal_role:
            mac_seq = f"v5mac{idx:03d}_{family[:16]}_{macro_focal_role}"
            print(f"  [V5.0 10-CAM + 16-MACRO] {mv_seq} & {mac_seq}", flush=True)
            for mv in V4_PURE_NATIVE_MACRO_16:
                send_cmd({
                    "cmd": "cam", "mode": "orbit", "center": "hand_object", "focal_actor": macro_focal_role,
                    "azim": mv["azim"], "elev": mv["elev"], "dist": mv["dist"],
                    "z_off": 0.0, "fov": mv["fov"], "near_clip": mv["near_clip"],
                    "cam_tag": mv["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
                })
                send_cmd({
                    "cmd": "shoot", "seq": mac_seq, "prefix": mv["tag"], "label": f"v5_macro_{family}",
                    "masks": False, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
                }, timeout_s=90.0)
            pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mac_seq, HDD_MACRO, False))
        else:
            print(f"  [V5.0 10-CAM SYNC] {mv_seq}", flush=True)
    finally:
        send_cmd({"cmd": "freeze", "on": False})


# ==============================================================================
# FAMILY A1: Living-World Natural NPC Cluster Hunting (ZERO spawn, ZERO clear!)
# ==============================================================================
def run_living_cluster_episode(
    idx: int, lt_name: str, hour: int, minute: int, weather: str,
    rng: random.Random, venue_cursor: int, pool, pending_futs: list,
) -> tuple[str, dict, dict] | None:
    candidates = rotated_venues(LIVING_CROWD_VENUES, venue_cursor)
    best_hunt, chosen_loc = None, None
    for loc in candidates[:8]:
        send_cmd({"cmd": "clear_npcs"})
        send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "street_level": True, "heading_deg": rng.choice([0, 90, 180, 270])}, timeout_s=120.0)
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
        # Let living Rockstar ambient crowds spawn and settle naturally into map chairs/conversations!
        time.sleep(2.5)
        hr = send_cmd({
            "cmd": "hunt_living_cluster",
            "radius": 30.0, "min_cluster": 2, "max_cluster": 5,
            "cluster_dist": 4.8, "cam_dist": 3.8, "hide_protagonist": True,
        }, timeout_s=45.0)
        if hr.get("ok") and int(hr.get("cluster_size", 0)) >= 2:
            best_hunt, chosen_loc = hr, loc
            break
        print(f"  [A1 HUNT] {loc['slug']}: {hr.get('error', 'no cluster')} (ambient={hr.get('total_ambient_found', 0)}), trying next...", flush=True)

    if not best_hunt or not chosen_loc:
        return None

    loc_slug = chosen_loc["slug"]
    roles = best_hunt["roles"]
    ep_seq = f"v5a1_{idx:03d}_living_cluster_{loc_slug[:18]}_{lt_name}"
    print(
        f"\n=== [V5.0 A1 LIVING_CLUSTER | idx={idx}] {ep_seq} @ {loc_slug} "
        f"| cluster={len(roles)} living NPCs (in_scenario={best_hunt.get('scenario_active_count')}, "
        f"total_ambient={best_hunt.get('total_ambient_found')}, pair_dist={best_hunt.get('avg_pair_dist_m')}m) ===",
        flush=True,
    )

    for r in roles:
        send_cmd({
            "cmd": "set_intent", "actor": r, "intent": "safe_everyday_hoi:living_world_natural_cluster",
            "task": ep_seq, "sub_phase": "01_natural_living_crowd", "control_cmd": "A1:NATURAL_WORLD_AI",
        })

    # Stage 1: Primary front vantage (48 frames live natural interaction with gentle group tracking!)
    send_cmd({
        "cmd": "cam", "pos": best_hunt["cam_pos"], "lookat": best_hunt["cam_lookat"],
        "fov": 50.0, "cam_tag": "exo_a1_living_primary", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_living_primary",
        "label": f"a1_living_cluster:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_mid": True, "track_dolly": True, "track_smooth": 0.35,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    # Mid-episode 4-cam milestone + full 10-cam EGO/EXO dome around the living crowd!
    shoot_sync_milestone_and_dome(
        idx, ep_seq, "a1_living", roles,
        best_hunt["cam_pos"], best_hunt["cam_pos_alt"], best_hunt["cam_lookat"],
        loc_slug, lt_name, f"living_cluster:{loc_slug}",
        pool, pending_futs, with_macro=False, dist_scale=1.22,
    )

    # Stage 2: Alternate 3/4 vantage (48 frames live natural continuation!)
    send_cmd({
        "cmd": "cam", "pos": best_hunt["cam_pos_alt"], "lookat": best_hunt["cam_lookat"],
        "fov": 50.0, "cam_tag": "exo_a1_living_alt", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_living_alt",
        "label": f"a1_living_cluster_alt:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_mid": True, "track_dolly": True, "track_smooth": 0.35,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    meta_extra = {
        "venue": loc_slug,
        "cluster_size": len(roles),
        "scenario_active_count": best_hunt.get("scenario_active_count", 0),
        "total_ambient_found": best_hunt.get("total_ambient_found", 0),
        "members": best_hunt.get("members", []),
    }
    return ep_seq, chosen_loc, meta_extra


# ==============================================================================
# FAMILY A2: Real World Scenario Chains (actors latch onto REAL map furniture!)
# ==============================================================================
def run_world_scenario_episode(
    idx: int, lt_name: str, hour: int, minute: int, weather: str,
    rng: random.Random, venue_cursor: int, pool, pending_futs: list,
) -> tuple[str, dict, dict] | None:
    candidates = rotated_venues(WORLD_SCENARIO_VENUES, venue_cursor)
    chosen_loc, active_roles, peds = None, [], {}
    for loc in candidates[:6]:
        send_cmd({"cmd": "clear_npcs"})
        tp = send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "street_level": True, "heading_deg": rng.choice([0, 90, 180, 270])}, timeout_s=120.0)
        if not tp.get("is_street_level", True):
            continue
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
        send_cmd({"cmd": "hide_protagonist", "on": True})
        # DO NOT clear ambient crowds! Spawn 3 diverse actors and send them straight to REAL map scenarios!
        used = set()
        latched = 0
        temp_peds = {}
        for i, off in enumerate(([0.0, 1.8, 0.0], [1.8, 2.4, 0.0], [-1.8, 2.4, 0.0]), start=1):
            role = f"actor_{i}"
            ped = pick_ped(rng, ["cultural_skin_tone_everyday", "fitness_athletes", "elderly_seniors"][i - 1], exclude_models=used)
            used.add(ped["model_name"])
            temp_peds[role] = ped
            sr = send_cmd({"cmd": "spawn", "role": role, "model": ped["model_name"], "offset": off, "face_player": False})
            if sr.get("ok"):
                ur = send_cmd({
                    "cmd": "use_world_scenario", "actor": role,
                    "radius": 16.0, "duration_ms": -1, "warp": False, "try_chain": True, "wait_frames": 18,
                })
                if ur.get("has_scenario_task") or ur.get("using_scenario"):
                    latched += 1
        if latched >= 1:
            chosen_loc = loc
            peds = temp_peds
            active_roles = sorted(temp_peds.keys())
            break
        print(f"  [A2 WORLD_SCEN] {loc['slug']}: 0 actors latched onto nearby map scenario, trying next...", flush=True)

    if not chosen_loc:
        return None

    loc_slug = chosen_loc["slug"]
    ep_seq = f"v5a2_{idx:03d}_world_scenario_{loc_slug[:16]}_{lt_name}"
    print(f"\n=== [V5.0 A2 WORLD_SCENARIO_CHAIN | idx={idx}] {ep_seq} @ {loc_slug} | actors={len(active_roles)} ===", flush=True)

    for r in active_roles:
        send_cmd({
            "cmd": "set_intent", "actor": r, "intent": "safe_everyday_hoi:native_world_scenario_chain",
            "task": ep_seq, "sub_phase": "01_walk_to_real_map_station", "control_cmd": "A2:TASK_USE_NEAREST_SCENARIO",
        })

    # Place wall-safe orbit camera focused tightly on actor_1 (prevents drift when actors walk to separate aisles!)
    c1 = send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "protagonist", "focal_actor": "actor_1",
        "azim": 35.0, "elev": 14.0, "dist": 3.4, "z_off": 0.15, "fov": 52.0,
        "cam_tag": "exo_a2_world_scen_track", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_world_scen_enter",
        "label": f"a2_world_scenario:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_actor": "actor_1", "track_dolly": True, "track_smooth": 0.40,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    c2 = send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "protagonist", "focal_actor": "actor_1",
        "azim": 145.0, "elev": 16.0, "dist": 3.2, "z_off": 0.15, "fov": 50.0,
        "cam_tag": "exo_a2_world_scen_active", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    shoot_sync_milestone_and_dome(
        idx, ep_seq, "a2_world_scen", active_roles,
        c1.get("pos", chosen_loc["pos"]), c2.get("pos", chosen_loc["pos"]), c2.get("target", chosen_loc["pos"]),
        loc_slug, lt_name, f"world_scenario:{loc_slug}",
        pool, pending_futs, with_macro=False, dist_scale=1.18,
    )

    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_world_scen_use",
        "label": f"a2_world_scenario_active:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_actor": "actor_1", "track_dolly": True, "track_smooth": 0.40,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    return ep_seq, chosen_loc, {"venue": loc_slug, "cast": {k: v["model_name"] for k, v in peds.items()}}


# ==============================================================================
# FAMILY A3: Genuine Street Walk-and-Talk (TASK_WANDER_AND_CONVERSE_WITH_PED)
# ==============================================================================
def run_street_wander_episode(
    idx: int, lt_name: str, hour: int, minute: int, weather: str,
    rng: random.Random, venue_cursor: int, pool, pending_futs: list,
) -> tuple[str, dict, dict] | None:
    candidates = rotated_venues(STREET_WALK_VENUES, venue_cursor)
    chosen_loc, peds = None, {}
    for loc in candidates[:6]:
        send_cmd({"cmd": "clear_npcs"})
        tp = send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "street_level": True, "heading_deg": rng.choice([0, 90, 180, 270])}, timeout_s=120.0)
        if not tp.get("is_street_level", True):
            print(f"  [A3 WALK] {loc['slug']}: landed above street (z={tp.get('pos',[0,0,0])[2]:.1f} vs road={tp.get('road_z')}), skipping...", flush=True)
            continue
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
        send_cmd({"cmd": "hide_protagonist", "on": True})
        # ZERO clearing of living pedestrians! Spawn 2 friends side-by-side on real bustling sidewalk!
        p1 = pick_ped(rng, "cultural_skin_tone_everyday")
        p2 = pick_ped(rng, "fitness_athletes", exclude_models={p1["model_name"]})
        s1 = send_cmd({"cmd": "spawn", "role": "actor_1", "model": p1["model_name"], "offset": [-0.55, 1.8, 0.0], "heading_offset_deg": 0.0, "face_player": False})
        s2 = send_cmd({"cmd": "spawn", "role": "actor_2", "model": p2["model_name"], "offset": [ 0.55, 1.8, 0.0], "heading_offset_deg": 0.0, "face_player": False})
        if s1.get("ok") and s2.get("ok"):
            wc = send_cmd({
                "cmd": "wander_converse", "actor1": "actor_1", "actor2": "actor_2",
                "p2": True, "p3": True, "block_events": False,
            }, timeout_s=45.0)
            if wc.get("ok"):
                print(f"  [A3 WALK ACTIVE] {loc['slug']}: mode={wc.get('mode')} speed1={wc.get('speed1')} speed2={wc.get('speed2')}", flush=True)
                chosen_loc = loc
                peds = {"actor_1": p1, "actor_2": p2}
                break
            print(f"  [A3 WALK] {loc['slug']}: actors did not start walking (speed1={wc.get('speed1')}, speed2={wc.get('speed2')}), trying next...", flush=True)
    if not chosen_loc:
        return None

    loc_slug = chosen_loc["slug"]
    ep_seq = f"v5a3_{idx:03d}_street_converse_{loc_slug[:16]}_{lt_name}"
    print(f"\n=== [V5.0 A3 STREET_WANDER_CONVERSE | idx={idx}] {ep_seq} @ {loc_slug} ===", flush=True)

    for r in ("actor_1", "actor_2"):
        send_cmd({
            "cmd": "set_intent", "actor": r, "intent": "safe_everyday_hoi:street_wander_and_converse",
            "task": ep_seq, "sub_phase": "01_street_stroll_converse", "control_cmd": "A3:TASK_WANDER_AND_CONVERSE_WITH_PED",
        })

    # Front-3/4 smooth dolly camera walking ahead of the conversing pair down the real city street!
    c1 = send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
        "azim": 30.0, "elev": 12.0, "dist": 4.2, "z_off": 0.15, "fov": 56.0,
        "cam_tag": "exo_a3_street_dolly_front", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_street_dolly_front",
        "label": f"a3_wander_converse:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_mid": True, "track_dolly": True, "track_smooth": 0.45,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    c2 = send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
        "azim": -35.0, "elev": 14.0, "dist": 4.4, "z_off": 0.15, "fov": 56.0,
        "cam_tag": "exo_a3_street_dolly_side", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    shoot_sync_milestone_and_dome(
        idx, ep_seq, "a3_street_walk", ["actor_1", "actor_2"],
        c1.get("pos", chosen_loc["pos"]), c2.get("pos", chosen_loc["pos"]), c2.get("target", chosen_loc["pos"]),
        loc_slug, lt_name, f"street_wander_converse:{loc_slug}",
        pool, pending_futs, with_macro=False, dist_scale=1.18,
    )

    # Re-frame wide 3/4 tracking camera after dome unfreeze so BOTH strolling friends stay centered!
    send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
        "azim": -35.0, "elev": 14.0, "dist": 4.4, "z_off": 0.15, "fov": 56.0,
        "cam_tag": "exo_a3_street_dolly_side", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_street_dolly_side",
        "label": f"a3_wander_converse_cont:{loc_slug}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 48, "stride_frames": 3, "track_mid": True, "track_dolly": True, "track_smooth": 0.45,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=260.0)

    return ep_seq, chosen_loc, {"venue": loc_slug, "cast": {k: v["model_name"] for k, v in peds.items()}}


# ==============================================================================
# FAMILY B1: Shared Open-Hood Real Vehicle Teamwork (3-4 Actors Around ONE Car!)
# ==============================================================================
def run_shared_car_episode(
    idx: int, lt_name: str, hour: int, minute: int, weather: str,
    rng: random.Random, venue_cursor: int, pool, pending_futs: list,
) -> tuple[str, dict, dict] | None:
    recipe = CAR_TEAM_RECIPES[(idx - 1) % len(CAR_TEAM_RECIPES)]
    vmodel = recipe["vehicles"][(idx - 1) % len(recipe["vehicles"])]
    candidates = rotated_venues(recipe["venues"], venue_cursor)

    veh_res, chosen_loc = None, None
    for loc in candidates[:8]:
        send_cmd({"cmd": "clear_npcs"})
        send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "street_level": True, "heading_deg": rng.choice([0, 90, 180, 270])}, timeout_s=120.0)
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
        send_cmd({"cmd": "hide_protagonist", "on": True})
        vr = send_cmd({
            "cmd": "spawn_shared_vehicle",
            "veh_id": "veh_1",
            "model": vmodel,
            "open_doors": [4],   # Open HOOD (bonnet) visibly!
            "engine_on": True,
            "use_road": False,
            "freeze_vehicle": False,
        }, timeout_s=60.0)
        if vr.get("ok"):
            veh_res, chosen_loc = vr, loc
            break
        print(f"  [B1 CAR] {loc['slug']} ({vmodel}): {vr.get('error')}, trying next venue...", flush=True)

    if not veh_res or not chosen_loc:
        return None

    loc_slug = chosen_loc["slug"]
    ep_seq = f"v5b1_{idx:03d}_{recipe['slug']}_{vmodel}_{lt_name}"
    stations = veh_res["stations"]
    print(
        f"\n=== [V5.0 B1 SHARED_CAR_TEAM | idx={idx}] {ep_seq} @ {loc_slug} "
        f"| car={vmodel} (hood_angle={veh_res.get('hood_angle')}, spot={veh_res.get('spot_source')}) ===",
        flush=True,
    )

    # Spawn 4 diverse/gloved actors around THAT SAME OPEN-HOOD CAR:
    #   actor_1 -> engine_front (gloved mechanic inspecting open engine bay!)
    #   actor_2 -> driver_door  (driver physically opening door & entering/exiting cabin!)
    #   actor_3 -> engine_right_fender (technician inspecting fender / logging checklist!)
    #   actor_4 -> passenger_door (vehicle owner/assistant checking phone/paying beside car!)
    station_order = [
        ("actor_1", "engine_front"),
        ("actor_2", "driver_door"),
        ("actor_3", "engine_right_fender"),
        ("actor_4", "passenger_door"),
    ]
    used: set[str] = set()
    peds: dict[str, dict] = {}
    for i, (role, st_key) in enumerate(station_order):
        ped = pick_ped(rng, recipe["strata"][i], exclude_models=used)
        used.add(ped["model_name"])
        peds[role] = ped
        sp = stations[st_key]
        send_cmd({
            "cmd": "spawn", "role": role, "model": ped["model_name"],
            "world_pos": station_xyz(sp), "heading_rad": float(sp["heading"]), "face_player": False,
        })

    roles = ["actor_1", "actor_2", "actor_3", "actor_4"]

    # STAGE 1 (36f, Hero 3/4 Front-Left View): Mechanics work over open hood + Driver opens & enters driver door!
    send_cmd({
        "cmd": "cam", "pos": veh_res["cam_pos"], "lookat": veh_res["cam_lookat"],
        "fov": 52.0, "cam_tag": "exo_b1_car_s1_frontleft", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    for r, sname in recipe["stage1_scens"].items():
        send_cmd({"cmd": "set_intent", "actor": r, "intent": recipe["intent"], "task": ep_seq, "sub_phase": "01_openhood_and_enter_car", "control_cmd": f"S1:{sname}"})
        send_cmd({"cmd": "action", "actor": r, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
    send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": recipe["intent"], "task": ep_seq, "sub_phase": "01_openhood_and_enter_car", "control_cmd": "S1:TASK_ENTER_VEHICLE"})
    send_cmd({"cmd": "vehicle_task", "actor": "actor_2", "veh_id": "veh_1", "task": "enter", "seat": -1, "speed": 1.15, "timeout_ms": 6000, "wait_frames": 0})
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_car_openhood_enter",
        "label": f"b1_car_s1:{vmodel}_enter_and_inspect",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 36, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=240.0)

    # STAGE 2 (36f, Alternate 3/4 Front-Right View): Driver steps out of car, mechanics swap to repair/tablet, owner pays!
    send_cmd({
        "cmd": "cam", "pos": veh_res["cam_pos_alt"], "lookat": veh_res["cam_lookat"],
        "fov": 52.0, "cam_tag": "exo_b1_car_s2_frontright", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    for r, sname in recipe["stage2_scens"].items():
        send_cmd({"cmd": "set_intent", "actor": r, "intent": recipe["intent"], "task": ep_seq, "sub_phase": "02_engine_repair_and_exit", "control_cmd": f"S2:{sname}"})
        send_cmd({"cmd": "action", "actor": r, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
    send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": recipe["intent"], "task": ep_seq, "sub_phase": "02_engine_repair_and_exit", "control_cmd": "S2:TASK_LEAVE_ANY_VEHICLE"})
    send_cmd({"cmd": "vehicle_task", "actor": "actor_2", "veh_id": "veh_1", "task": "leave", "wait_frames": 0})
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_car_repair_exit",
        "label": f"b1_car_s2:{vmodel}_repair_and_exit",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 36, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=240.0)

    # Peak Multi-Cam Dome (2xEGO + 8xEXO) + 16-View Macro right over the open-hood car crew!
    shoot_sync_milestone_and_dome(
        idx, ep_seq, "b1_shared_car", roles,
        veh_res["cam_pos"], veh_res["cam_pos_alt"], veh_res["cam_lookat"],
        loc_slug, lt_name, f"shared_car:{vmodel}:{recipe['slug']}",
        pool, pending_futs, with_macro=True, macro_focal_role="actor_1", dist_scale=1.35,
    )

    # STAGE 3 (30f, Hero 3/4 Front-Left): Driver walks to front-left fender to inspect engine + wrap-up!
    send_cmd({
        "cmd": "cam", "pos": veh_res["cam_pos"], "lookat": veh_res["cam_lookat"],
        "fov": 52.0, "cam_tag": "exo_b1_car_s3_wrapup", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    fl_sp = stations["engine_left_fender"]
    send_cmd({"cmd": "walk_to", "actor": "actor_2", "world_pos": station_xyz(fl_sp), "heading_rad": float(fl_sp["heading"]), "speed": 1.15, "duration_ms": 2800, "wait_frames": 18})
    for r, sname in recipe["stage3_scens"].items():
        send_cmd({"cmd": "set_intent", "actor": r, "intent": recipe["intent"], "task": ep_seq, "sub_phase": "03_post_check_wrapup", "control_cmd": f"S3:{sname}"})
        send_cmd({"cmd": "action", "actor": r, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "03_car_wrapup",
        "label": f"b1_car_s3:{vmodel}_wrapup",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 30, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=220.0)

    meta_extra = {
        "venue": loc_slug, "vehicle_model": vmodel, "hood_angle": veh_res.get("hood_angle"),
        "cast": {k: v["model_name"] for k, v in peds.items()},
    }
    return ep_seq, chosen_loc, meta_extra


# ==============================================================================
# FAMILY B2: Shared Real Physical Table / Workbench / Counter Teamwork!
# ==============================================================================
def run_shared_table_episode(
    idx: int, lt_name: str, hour: int, minute: int, weather: str,
    rng: random.Random, venue_cursor: int, pool, pending_futs: list,
) -> tuple[str, dict, dict] | None:
    recipe = TABLE_TEAM_RECIPES[(idx - 1) % len(TABLE_TEAM_RECIPES)]
    fmodel = recipe["furniture"][(idx - 1) % len(recipe["furniture"])]
    candidates = rotated_venues(recipe["venues"], venue_cursor)

    furn_res, chosen_loc = None, None
    for loc in candidates[:8]:
        send_cmd({"cmd": "clear_npcs"})
        tp = send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "street_level": True, "heading_deg": rng.choice([0, 90, 180, 270])}, timeout_s=120.0)
        if not tp.get("is_street_level", True):
            print(f"  [B2 TABLE] {loc['slug']}: landed above street (z={tp.get('pos',[0,0,0])[2]:.1f} vs road={tp.get('road_z')}), skipping...", flush=True)
            continue
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})
        send_cmd({"cmd": "hide_protagonist", "on": True})
        fr = send_cmd({
            "cmd": "spawn_shared_furniture",
            "prop_id": "shared_table_1",
            "model": fmodel,
            "station_pad": 0.48,
        }, timeout_s=60.0)
        if fr.get("ok"):
            furn_res, chosen_loc = fr, loc
            break
        print(f"  [B2 TABLE] {loc['slug']} ({fmodel}): {fr.get('error')}, trying next venue...", flush=True)

    if not furn_res or not chosen_loc:
        return None

    loc_slug = chosen_loc["slug"]
    ep_seq = f"v5b2_{idx:03d}_{recipe['slug']}_{lt_name}"
    stations = furn_res["stations"]
    print(
        f"\n=== [V5.0 B2 SHARED_TABLE_TEAM | idx={idx}] {ep_seq} @ {loc_slug} "
        f"| anchor={fmodel} (top_z={round(float(furn_res.get('table_top_z', 0.0)), 2)}) ===",
        flush=True,
    )

    station_order = [
        ("actor_1", "back_left"),
        ("actor_2", "back_right"),
        ("actor_3", "front_left"),
        ("actor_4", "front_right"),
    ]
    used: set[str] = set()
    peds: dict[str, dict] = {}
    for i, (role, st_key) in enumerate(station_order):
        ped = pick_ped(rng, recipe["strata"][i], exclude_models=used)
        used.add(ped["model_name"])
        peds[role] = ped
        sp = stations[st_key]
        send_cmd({
            "cmd": "spawn", "role": role, "model": ped["model_name"],
            "world_pos": station_xyz(sp), "heading_rad": float(sp["heading"]), "face_player": False,
        })

    roles = ["actor_1", "actor_2", "actor_3", "actor_4"]

    for si, st in enumerate(recipe["stages"], start=1):
        cpos = furn_res["cam_pos"] if st["cam"] == "primary" else furn_res["cam_pos_alt"]
        send_cmd({
            "cmd": "cam", "pos": cpos, "lookat": furn_res["cam_lookat"],
            "fov": 50.0, "cam_tag": f"exo_b2_table_s{si}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        for r, sname in st["scens"].items():
            send_cmd({"cmd": "set_intent", "actor": r, "intent": recipe["intent"], "task": ep_seq, "sub_phase": st["slug"], "control_cmd": f"S{si}:{sname}"})
            send_cmd({"cmd": "action", "actor": r, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
        send_cmd({
            "cmd": "shoot_burst", "seq": ep_seq, "prefix": st["slug"],
            "label": f"b2_{fmodel}:" + "+".join(st["scens"].values())[:44],
            "scene_tag": loc_slug, "lighting_tag": lt_name,
            "num_frames": st["nf"], "stride_frames": st["stride"], "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=240.0)

        if si == 2:
            shoot_sync_milestone_and_dome(
                idx, ep_seq, "b2_shared_table", roles,
                furn_res["cam_pos"], furn_res["cam_pos_alt"], furn_res["cam_lookat"],
                loc_slug, lt_name, f"shared_table:{fmodel}:{recipe['slug']}",
                pool, pending_futs, with_macro=True, macro_focal_role="actor_3", dist_scale=1.24,
            )

    meta_extra = {
        "venue": loc_slug, "furniture_model": fmodel, "table_top_z": furn_res.get("table_top_z"),
        "cast": {k: v["model_name"] for k, v in peds.items()},
    }
    return ep_seq, chosen_loc, meta_extra


def main():
    ap = argparse.ArgumentParser(description="Leonida-4D v5.0 Living-World & Shared-Anchor Capture Orchestrator")
    ap.add_argument("--max-episodes", type=int, default=300)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--families", type=str, default=",".join(ALL_FAMILIES),
                    help="Comma-separated families to cycle: living_cluster,shared_car_team,shared_table_team,street_wander_converse,world_scenario_chain")
    ap.add_argument("--pilot-only", action="store_true",
                    help="Run live pilot (1 episode per requested family, default 3: living_cluster,shared_car_team,shared_table_team or custom --families)")
    ap.add_argument("--min-free-gb", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=2026122905)
    ap.add_argument("--no-showcase-refresh", action="store_true")
    args = ap.parse_args()

    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in fams:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown family '{f}'; choices: {ALL_FAMILIES}")

    if args.pilot_only and args.families == ",".join(ALL_FAMILIES):
        # Default pilot covers ALL 4 core visual families: A1 living cluster, B1 open-hood car, B2 shared table, A3 street walk-and-talk
        fams = ["living_cluster", "shared_car_team", "shared_table_team", "street_wander_converse"]

    total_eps = len(fams) if args.pilot_only else args.max_episodes

    for d in (HDD_DATASET, HDD_EPISODES, HDD_MACRO, HDD_HDRIS, HDD_VIDEOS, SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)
    if STOP_FILE.exists():
        STOP_FILE.unlink()

    rng = random.Random(args.seed)
    darner = DarnerSession()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    pending_futs: list[concurrent.futures.Future] = []

    stats = {
        "version": "v5.0_living_world_and_shared_anchor",
        "pilot_only": args.pilot_only,
        "families": fams,
        "state": "starting",
        "episodes_captured": 0,
        "episodes_by_family": {f: 0 for f in ALL_FAMILIES},
        "episodes_qa_passed": 0,
        "episodes_qa_quarantined": 0,
        "hdris_done": 0,
        "total_frames_decoded": 0,
        "darner_restarts": 0,
        "target_episodes": total_eps,
        "decoded_episodes": [],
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
                    if qa.get("kind") != "v5_multiview":
                        if qa.get("qa_pass"):
                            stats["episodes_qa_passed"] += 1
                        else:
                            stats["episodes_qa_quarantined"] += 1
                        stats["decoded_episodes"].append({
                            "seq_name": res["seq_name"],
                            "family": qa.get("family"),
                            "num_frames": res.get("num_frames"),
                            "qa_pass": qa.get("qa_pass"),
                            "fail_reasons": qa.get("fail_reasons", []),
                            "actors": qa.get("max_primary_actors"),
                            "wall_clip": qa.get("wall_clip_ratio"),
                            "in_frame": qa.get("actors_in_frame_ratio"),
                            "xy_travel_m": qa.get("max_actor_xy_travel_m"),
                            "reproj_px": res.get("median_reproj_err_px"),
                        })
                    print(
                        f"  [V5.0 DECODED] {res['seq_name']}: {res['num_frames']}f ({res['decode_sec']}s) | "
                        f"QA={'PASS' if qa.get('qa_pass') else 'FAIL'} | "
                        f"actors={qa.get('max_primary_actors', '-')} | "
                        f"wall={qa.get('wall_clip_ratio', 0):.1%} | "
                        f"in_frame={qa.get('actors_in_frame_ratio', 1.0):.0%} | "
                        f"travel={qa.get('max_actor_xy_travel_m', '-')}m | "
                        f"reproj={res.get('median_reproj_err_px')}px",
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

        for step in range(total_eps):
            idx = args.start_index + step
            if STOP_FILE.exists():
                print(f"[STOP] Detected {STOP_FILE}; draining decode queue cleanly.", flush=True)
                break
            if free_gb(HDD_ROOT) < args.min_free_gb:
                print(f"[STOP] Free disk below {args.min_free_gb} GB.", flush=True)
                break

            harvest_done(wait_all=False)
            while len(pending_futs) >= 3:
                time.sleep(1.0)
                harvest_done(wait_all=False)

            family = fams[step % len(fams)]
            # Prefer bright daylight lighting on pilot so visual inspection is crystal clear
            if args.pilot_only:
                day_presets = [p for p in LIGHTING_PRESETS if p[0] in ("afternoon_clear", "midday_harsh", "golden_backlight", "overcast_diffuse")] or LIGHTING_PRESETS
                lt_name, hour, minute, weather = day_presets[step % len(day_presets)]
            else:
                lt_name, hour, minute, weather = LIGHTING_PRESETS[(idx - 1) % len(LIGHTING_PRESETS)]

            if consec_errors >= 2 or not darner.is_alive():
                print(f"[WATCHDOG] Restarting Darner (consec_errors={consec_errors})...", flush=True)
                darner.ensure_ready()
                consec_errors = 0

            t_ep = time.time()
            try:
                if family == "living_cluster":
                    res = run_living_cluster_episode(idx, lt_name, hour, minute, weather, rng, venue_cursor, pool, pending_futs)
                elif family == "world_scenario_chain":
                    res = run_world_scenario_episode(idx, lt_name, hour, minute, weather, rng, venue_cursor, pool, pending_futs)
                elif family == "street_wander_converse":
                    res = run_street_wander_episode(idx, lt_name, hour, minute, weather, rng, venue_cursor, pool, pending_futs)
                elif family == "shared_car_team":
                    res = run_shared_car_episode(idx, lt_name, hour, minute, weather, rng, venue_cursor, pool, pending_futs)
                else:
                    res = run_shared_table_episode(idx, lt_name, hour, minute, weather, rng, venue_cursor, pool, pending_futs)

                venue_cursor += 1
                send_cmd({"cmd": "hide_protagonist", "on": False})

                if res is None:
                    print(f"  [WARN] Family {family} could not initialize on step {step + 1}, advancing.", flush=True)
                    continue

                ep_seq, chosen_loc, meta_extra = res

                # Clean 360° Linear HDRI every 5th episode (not during quick pilot unless step==0)
                if (not args.pilot_only) and (step % 5 == 0):
                    hname = f"v5_hdri_{idx:03d}_{chosen_loc['slug']}_{lt_name}"
                    cm = send_cmd({"cmd": "shoot_cubemap", "name": hname, "height": 1.50, "raw_root": str(SCRATCH_ROOT)}, timeout_s=150.0)
                    if cm.get("ok"):
                        cube_dir = SCRATCH_ROOT / "hdris" / hname
                        stitch_one_hdri(cube_dir, HDD_HDRIS)
                        shutil.rmtree(cube_dir, ignore_errors=True)
                        stats["hdris_done"] += 1

                ep_mp4 = HDD_VIDEOS / f"{ep_seq}_multimodal.mp4"
                pending_futs.append(
                    pool.submit(
                        _decode_v50_episode_job,
                        SCRATCH_ROOT / ep_seq,
                        family,
                        ep_mp4,
                        meta_extra,
                        not args.no_showcase_refresh,
                    )
                )
                stats["episodes_captured"] += 1
                stats["episodes_by_family"][family] += 1
                stats["last_episode"] = ep_seq
                consec_errors = 0
                print(f"  [V5.0 GPU DONE in {time.time() - t_ep:.1f}s] {ep_seq} ({family})", flush=True)
                write_status("running")

            except Exception as e:
                import traceback
                consec_errors += 1
                print(f"  [WARN] V5.0 step {step + 1} ({family}) error (#{consec_errors}): {e}", flush=True)
                traceback.print_exc()
                try:
                    send_cmd({"cmd": "freeze", "on": False}, timeout_s=10.0)
                    send_cmd({"cmd": "hide_protagonist", "on": False}, timeout_s=10.0)
                except Exception:
                    pass
                time.sleep(2.0)

    finally:
        print("\n=== Draining v5.0 CPU decode queue & shutting down Darner cleanly ===", flush=True)
        harvest_done(wait_all=True)
        pool.shutdown(wait=True)
        darner.kill_residual()
        if not args.no_showcase_refresh:
            subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
        write_status("completed")
        print(f"V5.0 CAPTURE COMPLETE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
