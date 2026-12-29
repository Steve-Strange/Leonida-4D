#!/usr/bin/env python3
r"""
Leonida-4D v4.2 Story-Locomotion & 4-Person Fixed-Zone Teamwork Capture Engine.

Extends v4.1 long-horizon anti-clipping capture with TWO brand-new flagship episode modes,
100% pure Rockstar-authored native animations, gestures, locomotion, and prop-spawning scenarios
(ZERO ATTACH_ENTITY_TO_ENTITY static prop hacks, ZERO weapons/combat/violence, 100% safe_everyday_hoi):

  Mode A — `story` (6 Full-Story Street Walk + Social Greeting + Storefront/Market Browse +
                    Phone Pay + Consume/Depart Pipelines, 128-136 frames/episode):
    - Uses `find_clear_multi_stage(layout="corridor_shop")` for a verified flat, obstacle-free
      4.0 m walking approach corridor + storefront interaction zone + departure path.
    - Combines live street locomotion (`walk_to` with `world_pos` & companion `converse_with`),
      sex-matched native Rockstar social gestures (`gameplay@gestures@amb@male/female@common@standing`),
      smooth tracking camera (`shoot_burst` with `track_actor` / `track_mid`), pure-native prop
      scenarios (`pay_terminal_phone`, `stand_drink_cellphone`, `kneel_browse_box`, etc.),
      8 embedded synchronized EGO/EXO masked keyframes, + 10-cam `v4mv` + 16-view `v4mac` at peak!

  Mode B — `team` (6 Fixed-Zone 4-Person Collaborative Teamwork Pipelines in a single shared
                   2.4m+ cleared workspace, 112-120 frames/episode):
    - Uses `find_clear_multi_stage(num_actors=4, layout="quad_zone"|"semicircle")` so all 4
      diverse/gloved actors collaborate simultaneously around one shared workspace with zero
      body/limb overlap and zero camera occlusion.
    - 3 cohesive multi-actor stages (108 dynamic frames + 8 embedded synchronized EGO/EXO masked
      keyframes = 116 frames/episode) + 10-cam `v4mv` (center="group") + 16-view `v4mac`!

Generalized Post-Decode Anti-Clipping QA Gate (`audit_episode_clipping`) verifies ALL pairwise
3D actor separations (2, 3, or 4 actors), Z-alignment, wall-clip ratio, framing, and prop activity.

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
STATUS_FILE = HDD_ROOT / "v42_story_team_status.json"

CAT = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
PEDS_ALL = CAT["ped_catalog"]
PEDS_BY_STRATUM: dict[str, list[dict]] = {}
for _p in PEDS_ALL:
    PEDS_BY_STRATUM.setdefault(_p["stratum"], []).append(_p)

LOCATIONS_70 = CAT["expanded_locations"]
LOC_BY_SLUG: dict[str, dict] = {l["slug"]: l for l in LOCATIONS_70}

OPEN_VENUE_CATS = {
    "plaza", "hotel_plaza", "mall_plaza", "office_plaza", "park_nature", "park_zoo",
    "dock_marina", "dock_cargo", "farm_rural", "airport_terminal", "airport_hangar",
    "construction_site", "beach_market", "cafe_bistro", "warehouse", "warehouse_freight",
    "hotel", "workshop_auto", "workshop_carpentry", "workshop_garage", "workshop_marine",
    "hotel_boardwalk", "retail_street", "market_shop", "street_shop", "market",
    "market_grocery", "convenience_market", "cafe", "office", "office_tech",
}
OPEN_VENUES = [l for l in LOCATIONS_70 if l.get("venue_category") in OPEN_VENUE_CATS] or LOCATIONS_70

# Exact verified native scenario hash lookup from leonida_v3_diversity_catalog.json
SCEN_HASH: dict[str, int] = {
    s["slug"]: int(s["hash_int"])
    for s in CAT["collaborative_tasks_and_animations"]["verified_prop_spawning_scenarios"]
}

# Verified native standing gestures (sex-matched male/female dicts)
_GESTURES_RAW = CAT["collaborative_tasks_and_animations"]["verified_standing_gestures"]
MALE_GESTURE_DICT = _GESTURES_RAW["male_standing"]["dict"]
FEMALE_GESTURE_DICT = _GESTURES_RAW["female_standing"]["dict"]
GESTURE_MAP = {
    "greet": {
        "M": (MALE_GESTURE_DICT, "m_pos_greet_frontmid_r_001"),
        "F": (FEMALE_GESTURE_DICT, "f_pos_greet_frontmid_r_001"),
    },
    "greet_alt": {
        "M": (MALE_GESTURE_DICT, "m_pos_greet_frontmid_r_002"),
        "F": (FEMALE_GESTURE_DICT, "f_pos_greet_frontmid_r_002"),
    },
    "point": {
        "M": (MALE_GESTURE_DICT, "m_pos_point_frontmid_r_001"),
        "F": (FEMALE_GESTURE_DICT, "f_desp_point_frontmid_lr_002"),
    },
    "point_alt": {
        "M": (MALE_GESTURE_DICT, "m_pos_point_frontmid_r_002"),
        "F": (FEMALE_GESTURE_DICT, "f_conf_punct_frontmid_lr_001"),
    },
    "callout": {
        "M": (MALE_GESTURE_DICT, "m_pos_callout_fronthigh_r_001"),
        "F": (FEMALE_GESTURE_DICT, "f_callout_frontmid_r_001"),
    },
    "cheer": {
        "M": (MALE_GESTURE_DICT, "m_pos_cheer_frontmid_lr_001"),
        "F": (FEMALE_GESTURE_DICT, "f_cheer_punct_frontmid_r_001"),
    },
}

NIGHT_SUNSET_LIGHTING = [
    p for p in LIGHTING_PRESETS if p[0] in ("golden_backlight", "neon_night", "sunrise_warm")
] or LIGHTING_PRESETS


# ==============================================================================
# MODE A: 6 Full-Story Street Walk + Greeting + Browse + Pay + Consume/Depart
#         (4 continuous moving+interaction stages + 8 embedded EGO/EXO kf = 132f)
# ==============================================================================
STORY_PIPELINES = [
    {
        "slug": "st01_street_walk_cafe_order",
        "title_zh": "街区结伴步行→咖啡馆迎宾点单→手机支付→饮用离场",
        "intent": "safe_everyday_hoi:story_street_walk_cafe_order",
        "num_actors": 3,
        "has_companion": True,
        "strata": ["cultural_skin_tone_everyday", "gloved_medical_food_service", "body_morphology_diverse"],
        "sep_m": 1.70,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "preferred_venues": [
            "cafe_promenade_bistro", "vice_boardwalk", "vice_ayoka_ave", "cafe_orquidea",
            "cafe_robusta_coffee", "vice_acpc_plaza", "plaza_fenestra", "hotel_banner_spa",
        ],
        "s1_vendor_scen": "clean_counter_spraybottle",
        "s2_greet_a1": "greet",
        "s2_greet_a2": "greet_alt",
        "s2_greet_a3": "callout",
        "s2_browse_scens": {
            "actor_1": "texting_phone",
            "actor_2": "clean_counter_spraybottle",
            "actor_3": "read_magazine",
        },
        "s3_peak_scens": {
            "actor_1": "pay_terminal_phone",
            "actor_2": "counter_laptop",
            "actor_3": "stand_drink",
        },
        "s4_consume_scens": {
            "actor_1": "stand_drink_cellphone",
            "actor_2": "carry_putdown_drink_table",
            "actor_3": "stand_eat_sandwich",
        },
        "s4_alt_a1_scen": "stand_eat_sandwich",
    },
    {
        "slug": "st02_market_browse_and_buy",
        "title_zh": "步行逛集市杂货铺→问候指物→蹲检商品扫码→手机结账提箱离场",
        "intent": "safe_everyday_hoi:story_market_browse_and_buy",
        "num_actors": 2,
        "has_companion": False,
        "strata": ["cultural_skin_tone_everyday", "gloved_trades_industrial"],
        "sep_m": 1.75,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "preferred_venues": [
            "vice_surf_mart", "market_cane_grocery", "littlecuba_thrift", "keylento_247",
            "keylento_north_247", "market_blessed", "littlecuba_zolas", "mall_shady_grove",
        ],
        "s1_vendor_scen": "scan_warehouse_box",
        "s2_greet_a1": "point",
        "s2_greet_a2": "greet",
        "s2_browse_scens": {
            "actor_1": "kneel_browse_box",
            "actor_2": "scan_warehouse_box",
        },
        "s3_peak_scens": {
            "actor_1": "pay_terminal_phone",
            "actor_2": "tablet_stand",
        },
        "s4_consume_scens": {
            "actor_1": "carry_pickup_box",
            "actor_2": "carry_putdown_scanner",
        },
    },
    {
        "slug": "st03_street_encounter_photo_coffee",
        "title_zh": "滨海步道漫步偶遇好友→挥手叙旧→合拍留念→喝咖啡看地图",
        "intent": "safe_everyday_hoi:story_street_encounter_photo_coffee",
        "num_actors": 3,
        "has_companion": True,
        "strata": ["fitness_athletes", "cultural_skin_tone_everyday", "elderly_seniors"],
        "sep_m": 1.70,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "preferred_venues": [
            "vice_boardwalk", "vice_acpc_plaza", "plaza_fenestra", "plaza_new_quay",
            "hotel_banner_spa", "dock_harrison_harbor", "park_wildland_zoo", "downtown_arcadia",
        ],
        "s1_vendor_scen": "texting_phone",
        "s2_greet_a1": "greet",
        "s2_greet_a2": "callout",
        "s2_greet_a3": "greet_alt",
        "s2_browse_scens": {
            "actor_1": "stand_armscrossed",
            "actor_2": "check_map",
            "actor_3": "texting_phone",
        },
        "s3_peak_scens": {
            "actor_1": "camera_phone",
            "actor_2": "selfie_phone",
            "actor_3": "dslr_take_photo",
        },
        "s4_consume_scens": {
            "actor_1": "stand_drink",
            "actor_2": "stand_eat_sandwich",
            "actor_3": "check_map",
        },
        "s4_alt_a1_scen": "check_map",
    },
    {
        "slug": "st04_hardware_pickup_errand",
        "title_zh": "步行前往汽修五金铺→技师问候→清单核验→手机支付提货离场",
        "intent": "safe_everyday_hoi:story_hardware_pickup_errand",
        "num_actors": 2,
        "has_companion": False,
        "strata": ["body_morphology_diverse", "gloved_trades_industrial"],
        "sep_m": 1.80,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "preferred_venues": [
            "workshop_ziggys_auto", "workshop_samuels_carpentry", "workshop_vice_customs",
            "workshop_janjaks_garage", "workshop_brooks_boatworks", "workshop_nova_auto",
            "warehouse_ac_ambrosia", "construction_hoopla",
        ],
        "s1_vendor_scen": "drill_wall",
        "s2_greet_a1": "greet",
        "s2_greet_a2": "point",
        "s2_browse_scens": {
            "actor_1": "clipboard_inventory",
            "actor_2": "tablet_stand",
        },
        "s3_peak_scens": {
            "actor_1": "pay_terminal_phone",
            "actor_2": "clean_carpart_bench",
        },
        "s4_consume_scens": {
            "actor_1": "carry_pickup_box",
            "actor_2": "carry_putdown_drill",
        },
    },
    {
        "slug": "st05_street_food_stall_visit",
        "title_zh": "黄昏夜市街头漫步→铁板烧摊挥手看单→手机支付→品尝三明治与饮品",
        "intent": "safe_everyday_hoi:story_street_food_stall_visit",
        "num_actors": 2,
        "has_companion": False,
        "strata": ["cultural_skin_tone_everyday", "gloved_medical_food_service"],
        "sep_m": 1.75,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "prefer_sunset_night": True,
        "preferred_venues": [
            "vice_surf_mart", "cafe_promenade_bistro", "market_blessed", "littlecuba_zolas",
            "vice_boardwalk", "vice_ayoka_ave", "dock_harrison_harbor", "plaza_new_quay",
        ],
        "s1_vendor_scen": "flattopgrill_cook_meat",
        "s2_greet_a1": "greet_alt",
        "s2_greet_a2": "greet",
        "s2_browse_scens": {
            "actor_1": "texting_phone",
            "actor_2": "flattopgrill_cook_veggies",
        },
        "s3_peak_scens": {
            "actor_1": "pay_terminal_phone",
            "actor_2": "flattopgrill_cook_meat",
        },
        "s4_consume_scens": {
            "actor_1": "stand_eat_sandwich",
            "actor_2": "clean_counter_spraybottle",
        },
        "s4_second_a1_scen": "stand_drink",
    },
    {
        "slug": "st06_office_courier_delivery",
        "title_zh": "快递员穿过办公广场→前台问候→扫码核单→放箱签收离场",
        "intent": "safe_everyday_hoi:story_office_courier_delivery",
        "num_actors": 2,
        "has_companion": False,
        "strata": ["gloved_trades_industrial", "elderly_seniors"],
        "sep_m": 1.75,
        "wall_margin": 1.20,
        "approach_dist": 2.8,
        "preferred_venues": [
            "downtown_arcadia", "vice_524_offices", "downtown_alpha", "office_badger_datacenter",
            "office_fleeca_downtown", "civic_vice_hospital", "plaza_fenestra", "airport_vcia_terminal",
        ],
        "s1_vendor_scen": "counter_laptop",
        "s2_greet_a1": "greet",
        "s2_greet_a2": "greet_alt",
        "s2_browse_scens": {
            "actor_1": "scan_warehouse_box",
            "actor_2": "clipboard_inventory",
        },
        "s3_peak_scens": {
            "actor_1": "carry_putdown_box",
            "actor_2": "write_notebook",
        },
        "s4_consume_scens": {
            "actor_1": "tablet_stand",
            "actor_2": "carry_putdown_clipboard",
        },
    },
]


# ==============================================================================
# MODE B: 6 Fixed-Zone 4-Person Collaborative Teamwork Pipelines
#         (3 cohesive multi-actor stages x 36f + 8 embedded EGO/EXO kf = 116f)
# ==============================================================================
TEAM_PIPELINES = [
    {
        "slug": "tm01_auto_workshop_4p_crew",
        "title_zh": "汽修车间四人协同检修小组（底盘巡检+锤焊+清单平板+零件清理）",
        "intent": "safe_everyday_hoi:team_4p_auto_workshop_crew",
        "num_actors": 4,
        "layout": "quad_zone",
        "sep_m": 1.78,
        "wall_margin": 1.20,
        "strata": [
            "gloved_trades_industrial", "gloved_trades_industrial",
            "body_morphology_diverse", "gloved_trades_industrial",
        ],
        "preferred_venues": [
            "workshop_ziggys_auto", "workshop_vice_customs", "workshop_janjaks_garage",
            "workshop_buddys_scrap", "workshop_brooks_boatworks", "workshop_nova_auto",
            "workshop_samuels_carpentry", "airport_vcia_hangar", "warehouse_ac_ambrosia",
        ],
        "stages": [
            {
                "slug": "01_inspect_kneel_log_pick",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "inspect_car_undercarriage",
                    "actor_2": "kneel_hammer_ground",
                    "actor_3": "clipboard_inventory",
                    "actor_4": "carry_pickup_box",
                },
            },
            {
                "slug": "02_drill_hammer_tablet_clean",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "drill_wall",
                    "actor_2": "hammer_wall",
                    "actor_3": "tablet_stand",
                    "actor_4": "clean_carpart_bench",
                },
            },
            {
                "slug": "03_putdown_weld_note_sweep",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "carry_putdown_drill",
                    "actor_2": "weld_counter",
                    "actor_3": "write_notebook",
                    "actor_4": "sweep_dustpan",
                },
            },
        ],
    },
    {
        "slug": "tm02_cafe_bistro_4p_ecosystem",
        "title_zh": "咖啡馆四人服务与用餐生态（2员工喷擦电脑+2顾客支付餐饮社交）",
        "intent": "safe_everyday_hoi:team_4p_cafe_bistro_ecosystem",
        "num_actors": 4,
        "layout": "semicircle",
        "sep_m": 1.70,
        "wall_margin": 1.20,
        "strata": [
            "gloved_medical_food_service", "gloved_medical_food_service",
            "cultural_skin_tone_everyday", "elderly_seniors",
        ],
        "preferred_venues": [
            "cafe_promenade_bistro", "cafe_orquidea", "cafe_robusta_coffee",
            "cafe_rositas_cuban", "hotel_banner_spa", "plaza_fenestra",
            "plaza_new_quay", "vice_boardwalk", "vice_acpc_plaza",
        ],
        "stages": [
            {
                "slug": "01_prep_pos_pay_greet",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "lead_gestures": {"actor_4": "greet"},
                "scens": {
                    "actor_1": "clean_counter_spraybottle",
                    "actor_2": "counter_laptop",
                    "actor_3": "pay_terminal_phone",
                    "actor_4": "texting_phone",
                },
            },
            {
                "slug": "02_serve_tablet_sip_eat",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "carry_putdown_drink_table",
                    "actor_2": "tablet_stand",
                    "actor_3": "stand_drink_cellphone",
                    "actor_4": "stand_eat_sandwich",
                },
            },
            {
                "slug": "03_clear_log_drink_text",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "carry_putdown_spraybottlerag",
                    "actor_2": "clipboard_inventory",
                    "actor_3": "stand_drink",
                    "actor_4": "texting_phone",
                },
            },
        ],
    },
    {
        "slug": "tm03_warehouse_logistics_4p_hub",
        "title_zh": "仓储物流四人协作枢纽（搬箱+扫码+平板指挥清单+蹲检清扫）",
        "intent": "safe_everyday_hoi:team_4p_warehouse_logistics_hub",
        "num_actors": 4,
        "layout": "quad_zone",
        "sep_m": 1.82,
        "wall_margin": 1.25,
        "strata": [
            "gloved_trades_industrial", "gloved_trades_industrial",
            "cultural_skin_tone_everyday", "gloved_trades_industrial",
        ],
        "preferred_venues": [
            "warehouse_ac_ambrosia", "warehouse_cs_shipping", "dock_port_vc_terminal",
            "airport_vcia_hangar", "construction_hoopla", "construction_midtown",
        ],
        "stages": [
            {
                "slug": "01_pickup_scan_tablet_browse",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "carry_pickup_box",
                    "actor_2": "scan_warehouse_box",
                    "actor_3": "tablet_stand",
                    "actor_4": "kneel_browse_box",
                },
            },
            {
                "slug": "02_putdown_scan_point_sweep",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "lead_gestures": {"actor_3": "point"},
                "scens": {
                    "actor_1": "carry_putdown_box",
                    "actor_2": "scan_warehouse_box",
                    "actor_3": "clipboard_inventory",
                    "actor_4": "sweep_pushbroom",
                },
            },
            {
                "slug": "03_stage_putscan_audit_broom",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "carry_pickup_box",
                    "actor_2": "carry_putdown_scanner",
                    "actor_3": "clipboard_inventory",
                    "actor_4": "sweep_pushbroom",
                },
            },
        ],
    },
    {
        "slug": "tm04_landscaping_municipal_4p_crew",
        "title_zh": "市政园林四人户外养护小队（浇花剪枝+耙地吹叶+夹拾清扫+勘图巡检）",
        "intent": "safe_everyday_hoi:team_4p_landscaping_municipal_crew",
        "num_actors": 4,
        "layout": "quad_zone",
        "sep_m": 1.90,
        "wall_margin": 1.25,
        "strata": [
            "gloved_trades_industrial", "gloved_sports_riders_patrol",
            "gloved_trades_industrial", "elderly_seniors",
        ],
        "preferred_venues": [
            "park_abismo_key_state", "park_wildland_zoo", "rural_ambrosia_farms",
            "ambrosia_raceway", "hotel_banner_spa", "plaza_fenestra", "dock_harrison_harbor",
        ],
        "stages": [
            {
                "slug": "01_water_rake_grab_map",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "wateringcan_planters",
                    "actor_2": "rake_ground",
                    "actor_3": "grabberarm_trash",
                    "actor_4": "check_map",
                },
            },
            {
                "slug": "02_clip_blow_broom_binoc",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "hedgeclippers",
                    "actor_2": "leafblower",
                    "actor_3": "sweep_strawbroom",
                    "actor_4": "binoculars_look",
                },
            },
            {
                "slug": "03_putcan_rake_trash_log",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "carry_putdown_wateringcan",
                    "actor_2": "rake_ground",
                    "actor_3": "grabberarm_trash",
                    "actor_4": "clipboard_inventory",
                },
            },
        ],
    },
    {
        "slug": "tm05_street_market_4p_stall",
        "title_zh": "街头集市四人摊位协同（铁板烤制+喷擦扫码+手机付吃+拍照饮用）",
        "intent": "safe_everyday_hoi:team_4p_street_market_stall",
        "num_actors": 4,
        "layout": "semicircle",
        "sep_m": 1.72,
        "wall_margin": 1.20,
        "strata": [
            "gloved_medical_food_service", "gloved_medical_food_service",
            "cultural_skin_tone_everyday", "fitness_athletes",
        ],
        "preferred_venues": [
            "vice_surf_mart", "market_blessed", "market_cane_grocery", "vice_boardwalk",
            "cafe_promenade_bistro", "plaza_new_quay", "mall_shady_grove", "dock_harrison_harbor",
        ],
        "stages": [
            {
                "slug": "01_grill_clean_pay_photo",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "flattopgrill_cook_meat",
                    "actor_2": "clean_table_spraybottle",
                    "actor_3": "pay_terminal_phone",
                    "actor_4": "camera_phone",
                },
            },
            {
                "slug": "02_veggies_scan_eat_drink",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "flattopgrill_cook_veggies",
                    "actor_2": "scan_warehouse_box",
                    "actor_3": "stand_eat_sandwich",
                    "actor_4": "stand_drink",
                },
            },
            {
                "slug": "03_cook_putdown_sip_selfie",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "flattopgrill_cook_meat",
                    "actor_2": "carry_putdown_spraybottlerag",
                    "actor_3": "stand_drink_cellphone",
                    "actor_4": "selfie_phone",
                },
            },
        ],
    },
    {
        "slug": "tm06_commercial_cleaning_4p_squad",
        "title_zh": "商业空间四人专业保洁编队（擦窗拖地+喷台归位+推扫簸箕+拾捡核单）",
        "intent": "safe_everyday_hoi:team_4p_commercial_cleaning_squad",
        "num_actors": 4,
        "layout": "quad_zone",
        "sep_m": 1.90,
        "wall_margin": 1.25,
        "strata": [
            "gloved_trades_industrial", "gloved_medical_food_service",
            "gloved_trades_industrial", "gloved_medical_food_service",
        ],
        "preferred_venues": [
            "plaza_fenestra", "plaza_new_quay", "downtown_arcadia", "mall_shady_grove",
            "hotel_banner_spa", "airport_vcia_terminal", "vice_acpc_plaza", "office_badger_datacenter",
        ],
        "stages": [
            {
                "slug": "01_window_spray_pushbroom_grab",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "clean_window",
                    "actor_2": "clean_table_spraybottle",
                    "actor_3": "sweep_pushbroom",
                    "actor_4": "grabberarm_trash",
                },
            },
            {
                "slug": "02_mop_putspray_dustpan_clip",
                "nf": 36, "stride": 3, "cam_mode": "primary",
                "scens": {
                    "actor_1": "mop_floor",
                    "actor_2": "carry_putdown_spraybottlerag",
                    "actor_3": "sweep_dustpan",
                    "actor_4": "clipboard_inventory",
                },
            },
            {
                "slug": "03_mop_counter_strawbroom_note",
                "nf": 36, "stride": 3, "cam_mode": "alt",
                "scens": {
                    "actor_1": "mop_floor",
                    "actor_2": "clean_counter_spraybottle",
                    "actor_3": "sweep_strawbroom",
                    "actor_4": "write_notebook",
                },
            },
        ],
    },
]


def _validate_catalog_bindings() -> None:
    """Fail fast at startup if any scenario slug or preferred venue is missing from catalog."""
    for p in STORY_PIPELINES:
        for k in ("s1_vendor_scen", "s4_alt_a1_scen", "s4_second_a1_scen"):
            if p.get(k):
                assert p[k] in SCEN_HASH, f"Unknown story scenario: {p[k]}"
        for grp in ("s2_browse_scens", "s3_peak_scens", "s4_consume_scens"):
            for sname in p[grp].values():
                assert sname in SCEN_HASH, f"Unknown story scenario: {sname}"
    for p in TEAM_PIPELINES:
        for st in p["stages"]:
            for sname in st["scens"].values():
                assert sname in SCEN_HASH, f"Unknown team scenario: {sname}"
            for gname in st.get("lead_gestures", {}).values():
                assert gname in GESTURE_MAP, f"Unknown gesture key: {gname}"


_validate_catalog_bindings()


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


def build_venue_candidates(pipeline: dict, cursor: int) -> list[dict]:
    """Rotate pipeline-matched venues first, then append flat open fallback venues."""
    pref = [LOC_BY_SLUG[s] for s in pipeline.get("preferred_venues", []) if s in LOC_BY_SLUG]
    if pref:
        shift = cursor % len(pref)
        pref = pref[shift:] + pref[:shift]
    seen = {l["slug"] for l in pref}
    fb = [l for l in OPEN_VENUES if l["slug"] not in seen]
    if fb:
        fb_shift = cursor % len(fb)
        fb = fb[fb_shift:] + fb[:fb_shift]
    return pref + fb


def spot_xyz(sp: dict) -> list[float]:
    return [float(sp["x"]), float(sp["y"]), float(sp["z"])]


def audit_episode_clipping(
    ep_dir: Path,
    stage_info: dict | None = None,
    episode_mode: str = "story",
    expected_actors: int = 2,
) -> dict:
    """
    Generalized Quantitative Post-Decode Anti-Clipping QA Gate for 2, 3, OR 4 actors:
      1. Pairwise 3D torso separation >= 0.55 m across ALL actor pairs (i < j)
      2. Pairwise 3D minimum limb/bone separation >= 0.14 m across ALL actor pairs (every 3rd frame)
      3. Vertical actor Z-alignment <= 0.45 m across ALL actor pairs
      4. Depth-vs-Skeleton wall-clipping ratio <= 0.18 across ALL primary actors
         (excludes normal inter-actor walking occlusion where a closer actor covers a farther actor!)
      5. Actors-in-frame ratio >= 0.88 + prop activity metrics
    """
    ann_files = sorted((ep_dir / "annotations").glob("*.json"))
    if not ann_files:
        qa = {"qa_pass": False, "reason": "no_annotations", "total_frames": 0, "episode_mode": episode_mode}
        (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        return qa

    TORSO_BONES = ("SKEL_PELVIS", "SKEL_SPINE1", "SKEL_SPINE2", "SKEL_SPINE3", "SKEL_HEAD")
    z_diffs: list[float] = []
    min_torso_dists: list[float] = []
    min_any_bone_dists: list[float] = []
    wall_clipped_frames = 0
    checked_depth_frames = 0
    frames_with_prop = 0
    total_active_props = 0
    frames_actors_in_view = 0
    frames_all_actors_in_view = 0
    max_primary_actors = 0

    for idx_f, af in enumerate(ann_files):
        a = json.loads(af.read_text(encoding="utf-8"))
        fid = a.get("frame_id", af.stem)
        prim = [x for x in a.get("actors", []) if 0 < int(x.get("instance_id", 999)) < 100]
        max_primary_actors = max(max_primary_actors, len(prim))
        objs = [o for o in a.get("objects", []) if int(o.get("owner_actor_id", 0) or 0) > 0]
        if objs:
            frames_with_prop += 1
            total_active_props += len(objs)

        is_ego = (a.get("camera", {}).get("cam_type") == "ego") or ("_ego" in fid)
        n_in_view = 0
        for ac in prim:
            sp = ac.get("bones", {}).get("SKEL_SPINE2") or ac.get("bones", {}).get("SKEL_PELVIS")
            if sp and sp.get("pixel_2d") and sp.get("cam_3d") and float(sp["cam_3d"][2]) < -0.25:
                u0, v0 = float(sp["pixel_2d"][0]), float(sp["pixel_2d"][1])
                if 0.0 <= u0 <= 1920.0 and 0.0 <= v0 <= 1080.0:
                    n_in_view += 1

        req_in_view = 1 if is_ego else min(2, max(1, len(prim)))
        if n_in_view >= req_in_view:
            frames_actors_in_view += 1
        if len(prim) > 0 and n_in_view == len(prim):
            frames_all_actors_in_view += 1

        # Pairwise Z-alignment & 3D separation across ALL actor pairs (supports 2, 3, or 4 actors!)
        if len(prim) >= 2:
            torso_pts_per_actor = []
            all_pts_per_actor = []
            for ac in prim:
                bmap = ac.get("bones", {})
                tpts = [
                    np.asarray(bmap[k].get("world") or bmap[k].get("world_3d"), dtype=np.float32)
                    for k in TORSO_BONES
                    if k in bmap and (bmap[k].get("world") or bmap[k].get("world_3d"))
                ]
                torso_pts_per_actor.append(np.stack(tpts) if tpts else None)
                if idx_f % 3 == 0:
                    apts = [
                        np.asarray(v.get("world") or v.get("world_3d"), dtype=np.float32)
                        for v in bmap.values()
                        if (v.get("world") or v.get("world_3d"))
                    ]
                    all_pts_per_actor.append(np.stack(apts) if apts else None)

            for i in range(len(prim)):
                for j in range(i + 1, len(prim)):
                    pi, pj = prim[i], prim[j]
                    if pi.get("world_pos") and pj.get("world_pos"):
                        z_diffs.append(abs(float(pi["world_pos"][2]) - float(pj["world_pos"][2])))
                    ti, tj = torso_pts_per_actor[i], torso_pts_per_actor[j]
                    if ti is not None and tj is not None:
                        dmat = np.linalg.norm(ti[:, None, :] - tj[None, :, :], axis=-1)
                        min_torso_dists.append(float(dmat.min()))
                    if idx_f % 3 == 0:
                        ai_p, aj_p = all_pts_per_actor[i], all_pts_per_actor[j]
                        if ai_p is not None and aj_p is not None:
                            dm2 = np.linalg.norm(ai_p[:, None, :] - aj_p[None, :, :], axis=-1)
                            min_any_bone_dists.append(float(dm2.min()))

        # Wall-clipping detector on every 4th non-EGO, non-keyframe frame across ALL primary actors
        if idx_f % 4 == 0 and not fid.startswith("kf") and not is_ego:
            dp = ep_dir / "depth" / f"{fid}.npy"
            if dp.exists():
                depth_m = np.load(dp)
                h_im, w_im = depth_m.shape[:2]
                checked_depth_frames += 1

                # Precompute per-actor 2D skeleton bbox & median torso depth to distinguish
                # harmless inter-actor walking overlap from genuine wall/pillar clipping!
                actor_boxes = []
                for ac in prim:
                    us, vs, zs = [], [], []
                    for bk, bi in ac.get("bones", {}).items():
                        if bi.get("pixel_2d") and bi.get("cam_3d") and float(bi["cam_3d"][2]) < -0.25:
                            us.append(float(bi["pixel_2d"][0]))
                            vs.append(float(bi["pixel_2d"][1]))
                            if bk in TORSO_BONES:
                                zs.append(-float(bi["cam_3d"][2]))
                    if us and zs:
                        actor_boxes.append((
                            int(ac.get("instance_id", 0)),
                            min(us) - 24.0, min(vs) - 24.0, max(us) + 24.0, max(vs) + 24.0,
                            float(np.median(zs)),
                        ))

                frame_bad = False
                for ac in prim:
                    cid = int(ac.get("instance_id", 0))
                    bones = ac.get("bones", {})
                    n_tot, n_behind = 0, 0
                    for bk in TORSO_BONES:
                        bi = bones.get(bk)
                        if not bi or not bi.get("pixel_2d") or not bi.get("cam_3d"):
                            continue
                        u, v = int(round(bi["pixel_2d"][0])), int(round(bi["pixel_2d"][1]))
                        if 4 <= u < w_im - 4 and 4 <= v < h_im - 4:
                            zb = -float(bi["cam_3d"][2])
                            if zb <= 0.3:
                                continue
                            patch = depth_m[v - 2:v + 3, u - 2:u + 3]
                            zm = float(np.median(patch))
                            # Skip bone if another primary actor stands cleanly in front at depth ~zm
                            occluded_by_peer = any(
                                oid != cid and (x0 <= u <= x1) and (y0 <= v <= y1) and (oz < zb - 0.25) and (abs(oz - zm) < 0.50)
                                for (oid, x0, y0, x1, y1, oz) in actor_boxes
                            )
                            if occluded_by_peer:
                                continue
                            n_tot += 1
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
    avg_props = round(total_active_props / max(1, len(ann_files)), 2)
    in_frame_ratio = round(frames_actors_in_view / max(1, len(ann_files)), 4)
    all_in_frame_ratio = round(frames_all_actors_in_view / max(1, len(ann_files)), 4)

    reasons = []
    if max_z_diff > 0.45:
        reasons.append(f"z_mismatch={max_z_diff}m")
    if min_torso_m < 0.55:
        reasons.append(f"body_overlap={min_torso_m}m")
    if min_bone_m < 0.14:
        reasons.append(f"limb_overlap={min_bone_m}m")
    if wall_clip_ratio > 0.18:
        reasons.append(f"wall_clip_ratio={wall_clip_ratio:.2f}")
    if in_frame_ratio < 0.88:
        reasons.append(f"actors_in_frame={in_frame_ratio:.2f}")

    qa = {
        "qa_pass": len(reasons) == 0,
        "fail_reasons": reasons,
        "episode_mode": episode_mode,
        "expected_actors": expected_actors,
        "max_primary_actors": max_primary_actors,
        "total_frames": len(ann_files),
        "max_actor_z_diff_m": max_z_diff,
        "min_inter_actor_torso_dist_m": min_torso_m,
        "min_inter_actor_bone_dist_m": min_bone_m,
        "wall_clip_ratio": wall_clip_ratio,
        "actors_in_frame_ratio": in_frame_ratio,
        "all_actors_in_frame_ratio": all_in_frame_ratio,
        "checked_depth_frames": checked_depth_frames,
        "prop_active_frame_ratio": prop_rate,
        "avg_active_props_per_frame": avg_props,
        "stage_min_clearance_m": (stage_info or {}).get("min_clearance") or (stage_info or {}).get("min_clearance_m"),
    }
    (ep_dir / "clipping_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    return qa


def _decode_v42_episode_job(
    raw_seq_dir: Path,
    stage_info: dict,
    ep_mp4_path: Path,
    episode_mode: str,
    expected_actors: int,
    refresh_showcase: bool,
):
    t0 = time.time()
    seq_name = raw_seq_dir.name
    s = process_sequence(raw_seq_dir, HDD_EPISODES)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    ep_dir = HDD_EPISODES / seq_name
    qa = audit_episode_clipping(ep_dir, stage_info, episode_mode=episode_mode, expected_actors=expected_actors)
    mp4_ok = False
    if qa["qa_pass"]:
        try:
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


def shoot_multicam_milestone(
    ep_seq: str,
    tag_prefix: str,
    stage_res: dict,
    loc_slug: str,
    lt_name: str,
    label: str,
    num_actors: int,
):
    """Freeze 1 instant mid-episode and capture 4 synchronized cameras (2 EGO + 2 EXO) w/ exact per-actor masks!"""
    send_cmd({"cmd": "freeze", "on": True})
    if num_actors >= 4:
        ego_pairs = (("actor_1", "actor_3", "ego1"), ("actor_4", "actor_2", "ego2"))
        exo_fov = 48.0
    elif num_actors == 3:
        ego_pairs = (("actor_1", "actor_2", "ego1"), ("actor_2", "actor_1", "ego2"))
        exo_fov = 47.0
    else:
        ego_pairs = (("actor_1", "actor_2", "ego1"), ("actor_2", "actor_1", "ego2"))
        exo_fov = 45.0

    for ego_a, tgt_a, suf in ego_pairs:
        send_cmd({
            "cmd": "cam", "mode": "ego", "actor": ego_a, "lookat_actor": tgt_a,
            "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
            "cam_tag": f"{tag_prefix}_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": ep_seq, "prefix": f"{tag_prefix}_{suf}", "label": label,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=150.0)

    for cpos, suf in ((stage_res["cam_pos"], "exo_front"), (stage_res["cam_pos_alt"], "exo_side")):
        send_cmd({
            "cmd": "cam", "pos": cpos, "lookat": stage_res["cam_lookat"], "fov": exo_fov,
            "cam_tag": f"{tag_prefix}_{suf}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": ep_seq, "prefix": f"{tag_prefix}_{suf}", "label": label,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=150.0)
    send_cmd({"cmd": "freeze", "on": False})


def shoot_pure_native_multicam_and_macro(
    idx: int,
    pipeline: dict,
    actor_scens: dict[str, str],
    loc_slug: str,
    lt_name: str,
    pool,
    pending_futs: list,
):
    """
    Freeze right at active checkout/teamwork peak of pure Rockstar-programmed scenarios and capture:
      1. 10-Camera Synchronized Pure-Native Multi-View Dome (`v4mvXXX_...`, 2 EGO + 8 EXO + exact masks)
      2. 16-View Pure-Native Hand+Object Macro Turntable (`v4macXXX_...`, 0.56-0.60m, zero static attach!)
    """
    num_actors = int(pipeline["num_actors"])
    roles = [f"actor_{i}" for i in range(1, num_actors + 1)]
    focal_mac = roles[(idx - 1) % len(roles)]
    focal_scen = actor_scens.get(focal_mac, next(iter(actor_scens.values())))
    rig_name = "e01_04" if (idx % 2 == 1) else "cube15"
    rig = E01_04_RIG if rig_name == "e01_04" else CUBE15_RIG

    mv_seq = f"v4mv{idx:03d}_{pipeline['slug'][:22]}_{loc_slug[:14]}_{lt_name}_{rig_name}"
    mac_seq = f"v4mac{idx:03d}_{pipeline['slug'][:22]}_{focal_scen[:16]}"
    action_lbl = "native:" + "+".join(actor_scens[r] for r in roles if r in actor_scens)
    action_lbl = action_lbl[:64]

    dist_scale = 1.24 if num_actors >= 4 else (1.12 if num_actors == 3 else 1.0)
    center_mode = "group" if num_actors >= 3 else "duo"
    ego_pairs = (
        (("actor_1", "actor_3", "ego01_actor_1"), ("actor_4", "actor_2", "ego02_actor_4"))
        if num_actors >= 4 else
        (("actor_1", "actor_2", "ego01_actor_1"), ("actor_2", "actor_1", "ego02_actor_2"))
    )

    send_cmd({"cmd": "freeze", "on": True})
    # 1. 10-Camera Pure-Native EGO+EXO Sync Dome
    for ego_a, tgt_a, etag in ego_pairs:
        send_cmd({
            "cmd": "cam", "mode": "ego", "actor": ego_a, "lookat_actor": tgt_a,
            "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
            "cam_tag": etag, "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mv_seq, "prefix": etag, "label": action_lbl,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=150.0)

    for v in rig:
        is_close = v.get("center") == "protagonist"
        send_cmd({
            "cmd": "cam", "mode": "orbit",
            "center": "protagonist" if is_close else center_mode,
            "focal_actor": "actor_1",
            "azim": v["azim"], "elev": v["elev"],
            "dist": round(v["dist"] * (1.0 if is_close else dist_scale), 2),
            "z_off": v.get("z_off", 0.12), "fov": v["fov"], "roll_deg": v.get("roll", 0.0),
            "cam_tag": v["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mv_seq, "prefix": v["tag"], "label": action_lbl,
            "masks": True, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=150.0)
    pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mv_seq, HDD_DATASET, True))

    # 2. 16-View Pure-Native Hand+Object Macro Turntable (auto-locks onto engine-spawned prop in hand!)
    print(f"  [V4.2 PURE-NATIVE 10-CAM + 16-MACRO] {mv_seq} & {mac_seq} (focal={focal_mac}:{focal_scen})", flush=True)
    for mv in V4_PURE_NATIVE_MACRO_16:
        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "hand_object", "focal_actor": focal_mac,
            "azim": mv["azim"], "elev": mv["elev"], "dist": mv["dist"],
            "z_off": 0.0, "fov": mv["fov"], "near_clip": mv["near_clip"],
            "cam_tag": mv["tag"], "scene_tag": loc_slug, "lighting_tag": lt_name,
        })
        send_cmd({
            "cmd": "shoot", "seq": mac_seq, "prefix": mv["tag"], "label": f"native_macro_{focal_scen}",
            "masks": False, "scene_tag": loc_slug, "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=90.0)
    pending_futs.append(pool.submit(_decode_multiview_job, SCRATCH_ROOT / mac_seq, HDD_MACRO, False))
    send_cmd({"cmd": "freeze", "on": False})


def find_stage_for_pipeline(
    pipeline: dict,
    mode: str,
    rng: random.Random,
    venue_cursor: int,
    hour: int,
    minute: int,
    weather: str,
) -> tuple[dict | None, dict | None, int]:
    """Probe preferred venues first, then open fallbacks, until `find_clear_multi_stage` succeeds."""
    layout = "corridor_shop" if mode == "story" else pipeline.get("layout", "quad_zone")
    num_actors = int(pipeline["num_actors"])
    candidates = build_venue_candidates(pipeline, venue_cursor)
    tried = 0
    for loc in candidates[:8]:
        tried += 1
        send_cmd({"cmd": "clear_npcs"})
        heading = rng.choice([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
        send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "heading_deg": heading}, timeout_s=120.0)
        send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
        send_cmd({"cmd": "weather", "weather": weather, "freeze": True})

        margins = [pipeline["wall_margin"]]
        if pipeline["wall_margin"] > 1.05:
            margins.append(1.05)

        for wm in margins:
            cmd = {
                "cmd": "find_clear_multi_stage",
                "num_actors": num_actors,
                "min_sep": pipeline["sep_m"],
                "wall_margin": wm,
                "layout": layout,
            }
            if mode == "story":
                cmd["approach_dist"] = pipeline.get("approach_dist", 4.0)
            sr = send_cmd(cmd, timeout_s=45.0)
            if sr.get("ok"):
                return sr, loc, venue_cursor + tried
        print(
            f"  [ANTI-CLIP SKIP] {loc['slug']} could not fit {layout} ({num_actors}p, sep={pipeline['sep_m']}m), trying next venue...",
            flush=True,
        )
    return None, None, venue_cursor + tried


def run_story_episode(
    idx: int,
    pipeline: dict,
    stage_res: dict,
    chosen_loc: dict,
    lt_name: str,
    ep_seq: str,
    rng: random.Random,
    pool,
    pending_futs: list,
) -> dict[str, dict]:
    """
    Execute Mode A Full-Story Episode (~132 frames = 4 continuous moving+interaction stages +
    8 embedded synchronized EGO/EXO keyframes + 10-cam v4mv + 16-view v4mac at checkout peak).
    """
    loc_slug = chosen_loc["slug"]
    num_actors = int(pipeline["num_actors"])
    has_comp = bool(pipeline.get("has_companion")) and num_actors >= 3
    spots = stage_res["spots"]
    app_start = stage_res["approach_start"]
    comp_start = stage_res.get("companion_start") or app_start
    depart_end = stage_res.get("depart_end") or app_start
    sc_xyz = spot_xyz(stage_res["stage_center"])

    # Clear stray ambient peds/vehicles across BOTH storefront zone AND approach corridor!
    send_cmd({"cmd": "clear_stage_obstacles", "center": sc_xyz, "radius": 7.5})
    send_cmd({"cmd": "clear_stage_obstacles", "center": spot_xyz(app_start), "radius": 5.5})
    send_cmd({"cmd": "hide_protagonist", "on": True})

    # Spawn diverse cast: actor_1 (walker/customer) at approach_start, actor_2 (vendor/friend) at spots[1],
    # optional actor_3 (walking companion) at companion_start!
    used_models: set[str] = set()
    peds: dict[str, dict] = {}
    for i, stratum in enumerate(pipeline["strata"][:num_actors], start=1):
        role = f"actor_{i}"
        ped = pick_ped(rng, stratum, exclude_models=used_models)
        used_models.add(ped["model_name"])
        peds[role] = ped

    send_cmd({
        "cmd": "spawn", "role": "actor_1", "model": peds["actor_1"]["model_name"],
        "world_pos": spot_xyz(app_start), "heading_rad": float(app_start.get("heading", spots[0]["heading"])),
        "face_player": False,
    })
    send_cmd({
        "cmd": "spawn", "role": "actor_2", "model": peds["actor_2"]["model_name"],
        "world_pos": spot_xyz(spots[1]), "heading_rad": float(spots[1]["heading"]),
        "face_player": False,
    })
    if has_comp:
        send_cmd({
            "cmd": "spawn", "role": "actor_3", "model": peds["actor_3"]["model_name"],
            "world_pos": spot_xyz(comp_start), "heading_rad": float(comp_start.get("heading", spots[0]["heading"])),
            "face_player": False,
        })

    # ------------------------------------------------------------------
    # STAGE 1: Street Walk Approach along verified obstacle-free corridor (30f, stride 3, live all-actor tracking!)
    # ------------------------------------------------------------------
    cam_app = stage_res.get("cam_pos") or stage_res.get("cam_approach_pos")
    send_cmd({
        "cmd": "cam", "pos": cam_app,
        "lookat": stage_res["cam_lookat"],
        "fov": 54.0, "cam_tag": "exo_story_s1_track", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    send_cmd({
        "cmd": "set_intent", "actor": "actor_1", "intent": pipeline["intent"],
        "task": ep_seq, "sub_phase": "01_street_walk_approach", "control_cmd": "STAGE1:WALK_APPROACH",
    })
    send_cmd({
        "cmd": "set_intent", "actor": "actor_2", "intent": pipeline["intent"],
        "task": ep_seq, "sub_phase": "01_street_walk_approach", "control_cmd": f"STAGE1:{pipeline['s1_vendor_scen']}",
    })
    if has_comp:
        send_cmd({
            "cmd": "set_intent", "actor": "actor_3", "intent": pipeline["intent"],
            "task": ep_seq, "sub_phase": "01_street_walk_approach", "control_cmd": "STAGE1:CONVERSE_WALK",
        })

    # Vendor starts idle/work scenario at storefront; customer + companion walk smoothly down corridor!
    send_cmd({"cmd": "action", "actor": "actor_2", "scenario": SCEN_HASH[pipeline["s1_vendor_scen"]], "play_enter": True, "wait_frames": 0})
    send_cmd({
        "cmd": "walk_to", "actor": "actor_1",
        "world_pos": spot_xyz(spots[0]), "heading_rad": float(spots[0]["heading"]),
        "speed": 1.32, "duration_ms": 4800, "wait_frames": 0,
    })
    if has_comp:
        send_cmd({
            "cmd": "walk_to", "actor": "actor_3",
            "converse_with": "actor_1", "speed": 1.30, "duration_ms": 4800, "stop_dist": 0.55, "wait_frames": 0,
        })
    s1_burst = {
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_walk_approach",
        "label": f"01_walk_approach:{pipeline['s1_vendor_scen']}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 30, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
        "track_mid": True, "track_smooth": 0.40,
    }
    send_cmd(s1_burst, timeout_s=240.0)

    # ------------------------------------------------------------------
    # STAGE 2: Social Greeting Gesture (12f) + Walk Up to Zone & Browse/Inspect (20f) = 32f + kf2 (4f)
    # ------------------------------------------------------------------
    send_cmd({
        "cmd": "cam", "pos": stage_res["cam_pos"], "lookat": stage_res["cam_lookat"],
        "fov": 52.0 if not has_comp else 54.0,
        "cam_tag": "exo_story_s2_greet_browse", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    for role in peds:
        send_cmd({
            "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
            "task": ep_seq, "sub_phase": "02_greet_and_browse", "control_cmd": "STAGE2:GREET_GESTURE",
        })
    send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 4})
    send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 4})
    if has_comp:
        send_cmd({"cmd": "action", "actor": "actor_3", "face_actor": "actor_2", "wait_frames": 4})

    d1, c1 = gesture_for_ped(peds["actor_1"], pipeline["s2_greet_a1"])
    d2, c2 = gesture_for_ped(peds["actor_2"], pipeline["s2_greet_a2"])
    send_cmd({"cmd": "action", "actor": "actor_1", "dict": d1, "clip": c1, "loop": False, "wait_frames": 0})
    send_cmd({"cmd": "action", "actor": "actor_2", "dict": d2, "clip": c2, "loop": False, "wait_frames": 0})
    if has_comp and pipeline.get("s2_greet_a3"):
        d3, c3 = gesture_for_ped(peds["actor_3"], pipeline["s2_greet_a3"])
        send_cmd({"cmd": "action", "actor": "actor_3", "dict": d3, "clip": c3, "loop": False, "wait_frames": 0})

    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02a_social_greet",
        "label": f"02a_greet:{c1}+{c2}",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 12, "stride_frames": 3, "track_mid": True, "track_smooth": 0.40,
        "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=180.0)

    # Walk final steps cleanly into storefront zone (spots[0] / spots[2]), then begin browse/inspect scenarios!
    send_cmd({
        "cmd": "walk_to", "actor": "actor_1",
        "world_pos": spot_xyz(spots[0]), "heading_rad": float(spots[0]["heading"]),
        "speed": 1.25, "duration_ms": 2200, "wait_frames": 0,
    })
    if has_comp:
        send_cmd({
            "cmd": "walk_to", "actor": "actor_3",
            "world_pos": spot_xyz(spots[2]), "heading_rad": float(spots[2]["heading"]),
            "speed": 1.25, "duration_ms": 2200, "wait_frames": 24,
        })
    else:
        send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 24})

    send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 6})
    send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 6})
    if has_comp:
        send_cmd({"cmd": "action", "actor": "actor_3", "face_actor": "actor_2", "wait_frames": 4})

    for role, sname in pipeline["s2_browse_scens"].items():
        if role in peds:
            send_cmd({
                "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                "task": ep_seq, "sub_phase": "02_greet_and_browse", "control_cmd": f"STAGE2:{sname}",
            })
            send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})

    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "02b_zone_browse",
        "label": "02b_browse:" + "+".join(pipeline["s2_browse_scens"].values()),
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 20, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=210.0)

    shoot_multicam_milestone(
        ep_seq, "kf2_browse", stage_res, loc_slug, lt_name, "milestone_02_browse", num_actors=num_actors
    )

    # ------------------------------------------------------------------
    # STAGE 3: Phone Pay / Checkout / Peak Interaction (30f) + kf3 (4f) + 10-cam v4mv + 16-view v4mac!
    # ------------------------------------------------------------------
    send_cmd({
        "cmd": "cam", "pos": stage_res["cam_pos"], "lookat": stage_res["cam_lookat"],
        "fov": 45.0 if not has_comp else 47.0,
        "cam_tag": "exo_story_s3_checkout", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    for role, sname in pipeline["s3_peak_scens"].items():
        if role in peds:
            send_cmd({
                "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                "task": ep_seq, "sub_phase": "03_checkout_peak", "control_cmd": f"STAGE3:{sname}",
            })
            send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})

    send_cmd({
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "03_checkout_peak",
        "label": "03_peak:" + "+".join(pipeline["s3_peak_scens"].values()),
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": 30, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
    }, timeout_s=240.0)

    shoot_multicam_milestone(
        ep_seq, "kf3_checkout", stage_res, loc_slug, lt_name, "milestone_03_checkout", num_actors=num_actors
    )
    shoot_pure_native_multicam_and_macro(
        idx, pipeline, pipeline["s3_peak_scens"], loc_slug, lt_name, pool, pending_futs
    )

    # ------------------------------------------------------------------
    # STAGE 4: Consume / Pickup Goods (18-20f) + Depart Walk Onward (12-14f) = 32f
    # ------------------------------------------------------------------
    send_cmd({
        "cmd": "cam", "pos": stage_res["cam_pos_alt"], "lookat": stage_res["cam_lookat"],
        "fov": 46.0 if not has_comp else 48.0,
        "cam_tag": "exo_story_s4_consume_depart", "scene_tag": loc_slug, "lighting_tag": lt_name,
    })
    s4_scens = dict(pipeline["s4_consume_scens"])
    if pipeline.get("s4_alt_a1_scen") and (idx % 2 == 0):
        s4_scens["actor_1"] = pipeline["s4_alt_a1_scen"]

    for role, sname in s4_scens.items():
        if role in peds:
            send_cmd({
                "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                "task": ep_seq, "sub_phase": "04_consume_and_depart", "control_cmd": f"STAGE4:{sname}",
            })
            send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})

    if pipeline.get("s4_second_a1_scen"):
        # e.g., st05: eat sandwich (10f) -> drink beverage (10f) -> stroll depart (12f) = 32f
        send_cmd({
            "cmd": "shoot_burst", "seq": ep_seq, "prefix": "04a_consume_food",
            "label": f"04a_consume:{s4_scens['actor_1']}",
            "scene_tag": loc_slug, "lighting_tag": lt_name,
            "num_frames": 10, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=180.0)
        sec_scen = pipeline["s4_second_a1_scen"]
        send_cmd({
            "cmd": "set_intent", "actor": "actor_1", "intent": pipeline["intent"],
            "task": ep_seq, "sub_phase": "04_consume_and_depart", "control_cmd": f"STAGE4:{sec_scen}",
        })
        send_cmd({"cmd": "action", "actor": "actor_1", "scenario": SCEN_HASH[sec_scen], "play_enter": True, "wait_frames": 0})
        send_cmd({
            "cmd": "shoot_burst", "seq": ep_seq, "prefix": "04b_consume_drink",
            "label": f"04b_drink:{sec_scen}",
            "scene_tag": loc_slug, "lighting_tag": lt_name,
            "num_frames": 10, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=180.0)
        depart_frames = 12
    else:
        send_cmd({
            "cmd": "shoot_burst", "seq": ep_seq, "prefix": "04a_consume_pickup",
            "label": "04a_consume:" + "+".join(s4_scens.values()),
            "scene_tag": loc_slug, "lighting_tag": lt_name,
            "num_frames": 18, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
        }, timeout_s=210.0)
        depart_frames = 14

    # Smooth walk-off departure along obstacle-free corridor with live camera tracking!
    send_cmd({
        "cmd": "set_intent", "actor": "actor_1", "intent": pipeline["intent"],
        "task": ep_seq, "sub_phase": "04_consume_and_depart", "control_cmd": "STAGE4:WALK_DEPART",
    })
    send_cmd({
        "cmd": "walk_to", "actor": "actor_1",
        "world_pos": spot_xyz(depart_end), "speed": 1.22, "duration_ms": 3400, "wait_frames": 0,
    })
    if has_comp:
        send_cmd({
            "cmd": "set_intent", "actor": "actor_3", "intent": pipeline["intent"],
            "task": ep_seq, "sub_phase": "04_consume_and_depart", "control_cmd": "STAGE4:CONVERSE_DEPART",
        })
        send_cmd({
            "cmd": "walk_to", "actor": "actor_3",
            "converse_with": "actor_1", "speed": 1.22, "duration_ms": 3400, "stop_dist": 0.55, "wait_frames": 0,
        })
    dep_burst = {
        "cmd": "shoot_burst", "seq": ep_seq, "prefix": "04c_walk_depart",
        "label": "04c_depart_walk",
        "scene_tag": loc_slug, "lighting_tag": lt_name,
        "num_frames": depart_frames, "stride_frames": 3, "track_smooth": 0.45,
        "raw_root": str(SCRATCH_ROOT),
    }
    if has_comp:
        dep_burst["track_mid"] = True
        dep_burst["track_roles"] = ["actor_1", "actor_3"]
    else:
        dep_burst["track_actor"] = "actor_1"
    send_cmd(dep_burst, timeout_s=180.0)
    return peds


def run_team_episode(
    idx: int,
    pipeline: dict,
    stage_res: dict,
    chosen_loc: dict,
    lt_name: str,
    ep_seq: str,
    rng: random.Random,
    pool,
    pending_futs: list,
) -> dict[str, dict]:
    """
    Execute Mode B Fixed-Zone 4-Person Collaborative Teamwork Episode (~116 frames =
    3 cohesive 4-actor stages x 36f + 8 embedded sync EGO/EXO keyframes + 10-cam v4mv + 16-view v4mac).
    """
    loc_slug = chosen_loc["slug"]
    num_actors = int(pipeline["num_actors"])
    spots = stage_res["spots"]
    sc_xyz = spot_xyz(stage_res["stage_center"])

    send_cmd({"cmd": "clear_stage_obstacles", "center": sc_xyz, "radius": 7.0})
    send_cmd({"cmd": "hide_protagonist", "on": True})

    # Spawn all 4 distinct diverse/gloved actors at verified non-overlapping workspace spots!
    used_models: set[str] = set()
    peds: dict[str, dict] = {}
    for i in range(1, num_actors + 1):
        role = f"actor_{i}"
        stratum = pipeline["strata"][(i - 1) % len(pipeline["strata"])]
        ped = pick_ped(rng, stratum, exclude_models=used_models)
        used_models.add(ped["model_name"])
        peds[role] = ped
        sp = spots[i - 1]
        send_cmd({
            "cmd": "spawn", "role": role, "model": ped["model_name"],
            "world_pos": spot_xyz(sp), "heading_rad": float(sp["heading"]),
            "face_player": False,
        })

    # Execute all 3 collaborative stages continuously (3 x 36 = 108 dynamic frames + 8 keyframes = 116 frames!)
    for si, st in enumerate(pipeline["stages"], start=1):
        cpos = stage_res["cam_pos"] if st["cam_mode"] == "primary" else stage_res["cam_pos_alt"]
        send_cmd({
            "cmd": "cam", "pos": cpos, "lookat": stage_res["cam_lookat"], "fov": 49.0,
            "cam_tag": f"exo_team_{st['cam_mode']}_s{si}", "scene_tag": loc_slug, "lighting_tag": lt_name,
        })

        lead_gests = st.get("lead_gestures", {})
        if lead_gests:
            # First 12 frames: gesturing actor(s) wave/point while teammates begin their native scenarios!
            for role, sname in st["scens"].items():
                if role not in peds:
                    continue
                if role in lead_gests:
                    gd, gc = gesture_for_ped(peds[role], lead_gests[role])
                    send_cmd({
                        "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                        "task": ep_seq, "sub_phase": st["slug"], "control_cmd": f"STAGE{si}:GESTURE_{lead_gests[role]}",
                    })
                    send_cmd({"cmd": "action", "actor": role, "dict": gd, "clip": gc, "loop": False, "wait_frames": 0})
                else:
                    send_cmd({
                        "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                        "task": ep_seq, "sub_phase": st["slug"], "control_cmd": f"STAGE{si}:{sname}",
                    })
                    send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
            send_cmd({
                "cmd": "shoot_burst", "seq": ep_seq, "prefix": f"{st['slug']}_a",
                "label": f"{st['slug']}:gesture_lead",
                "scene_tag": loc_slug, "lighting_tag": lt_name,
                "num_frames": 12, "stride_frames": st["stride"], "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=180.0)
            # Remaining 24 frames: gesturing actor(s) transition smoothly into their native prop scenario!
            for role in lead_gests:
                if role in peds and role in st["scens"]:
                    sname = st["scens"][role]
                    send_cmd({
                        "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                        "task": ep_seq, "sub_phase": st["slug"], "control_cmd": f"STAGE{si}:{sname}",
                    })
                    send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
            send_cmd({
                "cmd": "shoot_burst", "seq": ep_seq, "prefix": f"{st['slug']}_b",
                "label": f"{st['slug']}:" + "+".join(st["scens"].values())[:48],
                "scene_tag": loc_slug, "lighting_tag": lt_name,
                "num_frames": max(12, st["nf"] - 12), "stride_frames": st["stride"], "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=240.0)
        else:
            for role, sname in st["scens"].items():
                if role in peds:
                    send_cmd({
                        "cmd": "set_intent", "actor": role, "intent": pipeline["intent"],
                        "task": ep_seq, "sub_phase": st["slug"], "control_cmd": f"STAGE{si}:{sname}",
                    })
                    send_cmd({"cmd": "action", "actor": role, "scenario": SCEN_HASH[sname], "play_enter": True, "wait_frames": 0})
            send_cmd({
                "cmd": "shoot_burst", "seq": ep_seq, "prefix": st["slug"],
                "label": f"{st['slug']}:" + "+".join(st["scens"].values())[:48],
                "scene_tag": loc_slug, "lighting_tag": lt_name,
                "num_frames": st["nf"], "stride_frames": st["stride"], "raw_root": str(SCRATCH_ROOT),
            }, timeout_s=260.0)

        # Embed 4-camera synchronized masked milestones after Stage 2 (+ 10-cam v4mv + 16-view v4mac!) & Stage 3
        if si == 2:
            shoot_multicam_milestone(
                ep_seq, f"kf{si}_{st['slug'][:14]}", stage_res, loc_slug, lt_name, f"milestone_{st['slug']}", num_actors=num_actors
            )
            shoot_pure_native_multicam_and_macro(
                idx, pipeline, st["scens"], loc_slug, lt_name, pool, pending_futs
            )
        elif si == 3:
            shoot_multicam_milestone(
                ep_seq, f"kf{si}_{st['slug'][:14]}", stage_res, loc_slug, lt_name, f"milestone_{st['slug']}", num_actors=num_actors
            )

    return peds


def main():
    ap = argparse.ArgumentParser(
        description="Leonida-4D v4.2 Story-Locomotion & 4-Person Fixed-Zone Teamwork Capture Orchestrator"
    )
    ap.add_argument("--max-episodes", type=int, default=300)
    ap.add_argument("--start-index", type=int, default=124)
    ap.add_argument("--mode", choices=["mixed", "story", "team"], default="mixed")
    ap.add_argument("--pilot-only", action="store_true", help="Run a 2-episode live pilot (1 story + 1 4p-team in mixed mode) to visually verify before full daemon")
    ap.add_argument("--min-free-gb", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=2026122904)
    ap.add_argument("--no-showcase-refresh", action="store_true")
    args = ap.parse_args()

    total_eps = 2 if args.pilot_only else args.max_episodes

    for d in (HDD_DATASET, HDD_EPISODES, HDD_MACRO, HDD_HDRIS, HDD_VIDEOS, SCRATCH_ROOT):
        d.mkdir(parents=True, exist_ok=True)
    if STOP_FILE.exists():
        STOP_FILE.unlink()

    rng = random.Random(args.seed)
    darner = DarnerSession()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    pending_futs: list[concurrent.futures.Future] = []

    stats = {
        "version": "v4.2_story_locomotion_and_4p_teamwork",
        "mode": args.mode,
        "pilot_only": args.pilot_only,
        "state": "starting",
        "episodes_captured": 0,
        "story_episodes_captured": 0,
        "team_episodes_captured": 0,
        "episodes_qa_passed": 0,
        "episodes_qa_quarantined": 0,
        "hdris_done": 0,
        "total_frames_decoded": 0,
        "darner_restarts": 0,
        "target_episodes": total_eps,
        "start_index": args.start_index,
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
                    if qa.get("kind") != "pure_native_multiview":
                        if qa.get("qa_pass"):
                            stats["episodes_qa_passed"] += 1
                        else:
                            stats["episodes_qa_quarantined"] += 1
                    print(
                        f"  [V4.2 DECODED] {res['seq_name']}: {res['num_frames']}f ({res['decode_sec']}s) | "
                        f"QA={'PASS' if qa.get('qa_pass') else 'FAIL'} | "
                        f"actors={qa.get('max_primary_actors', '-')} | "
                        f"wall_clip={qa.get('wall_clip_ratio', 0):.1%} | "
                        f"torso_sep={qa.get('min_inter_actor_torso_dist_m', '-')}m | "
                        f"in_frame={qa.get('actors_in_frame_ratio', 1.0):.0%} | "
                        f"prop_rate={qa.get('prop_active_frame_ratio', 0):.0%} | "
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
    story_cursor = 0
    team_cursor = 0
    venue_cursor = 0

    try:
        darner.ensure_ready()
        write_status("running")

        for step in range(total_eps):
            idx = args.start_index + step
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

            if args.mode == "mixed":
                ep_mode = "story" if (step % 2 == 0) else "team"
            else:
                ep_mode = args.mode

            if ep_mode == "story":
                pipeline = STORY_PIPELINES[story_cursor % len(STORY_PIPELINES)]
                story_cursor += 1
            else:
                pipeline = TEAM_PIPELINES[team_cursor % len(TEAM_PIPELINES)]
                team_cursor += 1

            if pipeline.get("prefer_sunset_night"):
                lt_name, hour, minute, weather = NIGHT_SUNSET_LIGHTING[step % len(NIGHT_SUNSET_LIGHTING)]
            else:
                lt_name, hour, minute, weather = LIGHTING_PRESETS[(idx - 1) % len(LIGHTING_PRESETS)]

            ep_seq = f"v4lh{idx:03d}_{pipeline['slug']}_{lt_name}"

            if (HDD_EPISODES / ep_seq / "clipping_qa.json").exists():
                print(f"[SKIP] {ep_seq} exists, advancing.", flush=True)
                continue

            if consec_errors >= 2 or not darner.is_alive():
                print(f"[WATCHDOG] Restarting Darner (consec_errors={consec_errors})...", flush=True)
                darner.ensure_ready()
                consec_errors = 0

            t_ep = time.time()
            try:
                stage_res, chosen_loc, venue_cursor = find_stage_for_pipeline(
                    pipeline, ep_mode, rng, venue_cursor, hour, minute, weather
                )
                if not stage_res or not chosen_loc:
                    print(f"  [WARN] Could not find clear multi-actor stage after 8 venues for {ep_seq}, continuing.", flush=True)
                    continue

                print(
                    f"\n=== [V4.2 {ep_mode.upper()} {step + 1}/{total_eps} | idx={idx}] {ep_seq} @ {chosen_loc['slug']} "
                    f"| {pipeline['num_actors']}p | layout={stage_res.get('layout')} "
                    f"| clear={stage_res.get('min_clearance')}m | dz={stage_res.get('z_diff_m')}m "
                    f"| {pipeline['title_zh']} ===",
                    flush=True,
                )

                # Clean 360° Linear HDRI every 5th episode (and on pilot episode 1)
                if step % 5 == 0:
                    hname = f"v4lh_{idx:03d}_{chosen_loc['slug']}_{lt_name}"
                    cm = send_cmd({"cmd": "shoot_cubemap", "name": hname, "height": 1.50, "raw_root": str(SCRATCH_ROOT)}, timeout_s=150.0)
                    if cm.get("ok"):
                        cube_dir = SCRATCH_ROOT / "hdris" / hname
                        stitch_one_hdri(cube_dir, HDD_HDRIS)
                        shutil.rmtree(cube_dir, ignore_errors=True)
                        stats["hdris_done"] += 1

                if ep_mode == "story":
                    peds = run_story_episode(idx, pipeline, stage_res, chosen_loc, lt_name, ep_seq, rng, pool, pending_futs)
                    stats["story_episodes_captured"] += 1
                else:
                    peds = run_team_episode(idx, pipeline, stage_res, chosen_loc, lt_name, ep_seq, rng, pool, pending_futs)
                    stats["team_episodes_captured"] += 1

                send_cmd({"cmd": "hide_protagonist", "on": False})

                ep_mp4 = HDD_VIDEOS / f"{ep_seq}_multimodal.mp4"
                pending_futs.append(
                    pool.submit(
                        _decode_v42_episode_job,
                        SCRATCH_ROOT / ep_seq,
                        stage_res,
                        ep_mp4,
                        ep_mode,
                        int(pipeline["num_actors"]),
                        not args.no_showcase_refresh,
                    )
                )
                stats["episodes_captured"] += 1
                stats["last_episode"] = ep_seq
                consec_errors = 0
                cast_str = " + ".join(f"{r}={p['model_name']}" for r, p in sorted(peds.items()))
                print(
                    f"  [V4.2 GPU DONE in {time.time() - t_ep:.1f}s] {ep_seq} ({ep_mode}, {pipeline['num_actors']}p) | {cast_str}",
                    flush=True,
                )
                write_status("running")

            except Exception as e:
                import traceback
                consec_errors += 1
                print(f"  [WARN] V4.2 Episode {ep_seq} error (#{consec_errors}): {e}", flush=True)
                traceback.print_exc()
                try:
                    send_cmd({"cmd": "freeze", "on": False}, timeout_s=10.0)
                    send_cmd({"cmd": "hide_protagonist", "on": False}, timeout_s=10.0)
                except Exception:
                    pass
                shutil.rmtree(SCRATCH_ROOT / ep_seq, ignore_errors=True)
                time.sleep(2.0)

    finally:
        print("\n=== Draining v4.2 CPU decode queue & shutting down Darner cleanly ===", flush=True)
        harvest_done(wait_all=True)
        pool.shutdown(wait=True)
        darner.kill_residual()
        if not args.no_showcase_refresh:
            subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
        write_status("completed")
        print(f"V4.2 STORY & 4P-TEAM CAPTURE COMPLETE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
