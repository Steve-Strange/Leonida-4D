#!/usr/bin/env python3
r"""
Leonida-4D v3 Massive Diversity, Gloved/Skin-Diverse Hands, Multi-Prop & Collaborative Task-Flow Capture Daemon.

Directly implements all 3 expansion priorities on top of D:\GTA6-MV-Bench (14.7 TB free):
  1. Ped, Skin-Tone, Body-Morphology & Gloved-Hand Generalization:
     - Uses 130 verified diverse GTA VI peds (74 gloved trades/medical/riders/chefs + 56 skin-tone/elderly/heavy/athlete peds)
       across 70 verified dry indoor/semi-indoor/outdoor Leonida locations x 7 lighting regimes.
     - Hides default protagonist (`hide_protagonist=True`) on 75% of scenes so two freshly spawned diverse/gloved
       actors (`actor_1`, `actor_2`) serve as focal hands & bodies (zero single-protagonist hand bias!).
  2. Rich Multi-Prop x Multi-Grip x Active-Action HOI:
     - Samples from 116 verified safe everyday `prop_am_*` objects across 9 categories (boxes/bags, drinkware,
       smartphones/tech, hand tools, cleaning/garden, food/dining, sports, office, cameras/audio) using 6 calibrated
       grasp archetypes (`palm_flat`, `cylinder_wrap`, `tool_handle`, `bimanual_box`, `hanging_carry`, `long_shaft`)
       on both R (`0x590E`) and L (`0x872E`) hands + 59 verified prop-spawning scenarios + carry/work/gesture clips!
     - Automatically shoots 16-View <0.25 mm/px Macro Close-Up Hand+Object Turntables focused on the gloved/diverse focal hand!
  3. Full Multi-Stage Two-Person Collaborative Task-Flow Episodes (every 2nd cycle -> 1080p 8-Panel MP4 + Desktop Showcase!):
     - 6 end-to-end collaborative task flows with real walking approach (`walk_to`), reaching, real physical in-engine
       object handover (`transfer_prop` from Actor 1's hand to Actor 2's hand!), shared-space co-work, dynamic tracking
       camera, synchronized EGO+EXO keyframes, 42-landmark contact physics, and automatic sync to 50901 Desktop Showcase!

100% safe_everyday_hoi (ZERO weapons, ZERO firearms, ZERO violence).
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

from agent_director import send_cmd, IPC_DIR
from process_dataset import process_sequence
from render_multimodal_video import build_episode_video
from stitch_cubemap_hdri import stitch_one_hdri
from run_continuous_capture import LIGHTING_PRESETS, E01_04_RIG, CUBE15_RIG, free_gb, append_index_rows
from run_massive_capture_v2 import DarnerSession, MACRO_16_VIEWS

RC_ROOT = Path(r"E:\Games\GTA6-VIctory\ResearchCapture")
CATALOG_PATH = RC_ROOT / "leonida_v3_diversity_catalog.json"
OPEN_EXTRACTION = Path(r"E:\Games\GTA6-VIctory\OpenRelease\Leonida-4D\extraction")
SCRATCH_ROOT = RC_ROOT / "raw_scratch"
HDD_ROOT = Path(r"D:\GTA6-MV-Bench")
HDD_DATASET = HDD_ROOT / "dataset"
HDD_EPISODES = HDD_ROOT / "episodes"
HDD_MACRO = HDD_ROOT / "macro_scans"
HDD_HDRIS = HDD_ROOT / "hdris"
HDD_VIDEOS = HDD_ROOT / "videos"
STOP_FILE = HDD_ROOT / "STOP_CAPTURE.txt"
STATUS_FILE = HDD_ROOT / "v3_capture_status.json"

CAT = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
PEDS_ALL = CAT["ped_catalog"]
PEDS_BY_STRATUM: dict[str, list[dict]] = {}
for _p in PEDS_ALL:
    PEDS_BY_STRATUM.setdefault(_p["stratum"], []).append(_p)
GLOVED_STRATA = ["gloved_trades_industrial", "gloved_sports_riders_patrol", "gloved_medical_food_service"]
DIVERSE_SKIN_STRATA = ["cultural_skin_tone_everyday", "fitness_athletes", "elderly_seniors", "body_morphology_diverse"]

PROPS_ALL = CAT["safe_handheld_prop_catalog"]
PROPS_BY_CAT: dict[str, list[dict]] = {}
for _o in PROPS_ALL:
    PROPS_BY_CAT.setdefault(_o["category"], []).append(_o)
GRASP_ARCH = CAT["grasp_attach_archetypes"]
LOCATIONS_70 = CAT["expanded_locations"]
OPEN_VENUE_CATS = {
    "plaza", "hotel_plaza", "mall_plaza", "office_plaza", "park_nature", "park_zoo",
    "dock_marina", "dock_cargo", "farm_rural",
    "airport_terminal", "airport_hangar", "construction_site", "beach_market",
    "cafe_bistro", "warehouse", "warehouse_freight", "hotel",
}
OPEN_COLLAB_LOCS = [l for l in LOCATIONS_70 if l.get("venue_category") in OPEN_VENUE_CATS] or LOCATIONS_70
FALLBACK_VERIFIED_PROPS = [
    "prop_am_coffee_mokka_pot_01a", "prop_am_walkie_talkie_01a",
    "prop_am_tool_spanner_01a", "prop_am_book_architecture_01a", "prop_am_camera_video_01a",
]
SCENARIOS_59 = CAT["collaborative_tasks_and_animations"]["verified_prop_spawning_scenarios"]
PROP_SCENARIOS_NATIVE = [
    s for s in SCENARIOS_59
    if s.get("category") != "social_neutral" and s.get("slug") not in ("stand_squats", "stretch_arms")
] or SCENARIOS_59
_RAW_GESTURES = CAT["collaborative_tasks_and_animations"]["verified_standing_gestures"]
if isinstance(_RAW_GESTURES, dict):
    GESTURES_20 = [
        {"dict": grp["dict"], "clip": clip_name, "group": grp_key}
        for grp_key, grp in _RAW_GESTURES.items()
        for clip_name in grp.get("clips", [])
    ]
else:
    GESTURES_20 = list(_RAW_GESTURES)
CARRY_DICTS = CAT["collaborative_tasks_and_animations"]["verified_atlas_carry_and_work_dicts"]

# Strict semantic binding between prop categories and real Rockstar-programmed carry/pickup/putdown clips
CAT_TO_MATCHED_CLIPS = {
    "boxes_bags_containers": [d for d in CARRY_DICTS if any(k in d for k in ("@box@", "@sack@"))] or CARRY_DICTS[:3],
    "drinkware": [d for d in CARRY_DICTS if any(k in d for k in ("@drink@", "@proteinshaker@"))] or CARRY_DICTS[:3],
    "smartphones_tech": [d for d in CARRY_DICTS if any(k in d for k in ("@tablet@", "@scanner@"))] or CARRY_DICTS[:3],
    "hand_tools": [d for d in CARRY_DICTS if any(k in d for k in ("@drill@", "@hammer@", "@jackhammer@"))] or CARRY_DICTS[:3],
    "cleaning_garden": [d for d in CARRY_DICTS if any(k in d for k in ("@broom", "@spray", "@rag@", "@rake@", "@wateringcan@", "@leafblower@", "@grabberarm@"))] or CARRY_DICTS[:3],
    "food_dining": [d for d in CARRY_DICTS if any(k in d for k in ("@drink@", "@box@"))] or CARRY_DICTS[:3],
    "sports_recreation": [d for d in CARRY_DICTS if any(k in d for k in ("@dumbbell@", "@golf", "@proteinshaker@"))] or CARRY_DICTS[:3],
    "office_stationery": [d for d in CARRY_DICTS if any(k in d for k in ("@clipboard@", "@magazine@", "@tablet@"))] or CARRY_DICTS[:3],
    "cameras_audio": [d for d in CARRY_DICTS if any(k in d for k in ("@scanner@", "@tablet@", "@clipboard@"))] or CARRY_DICTS[:3],
}

# 8 End-to-End Programmed Task-Flow & IK-Converged Handover Flows (rotated cleanly via idx // 2!)
COLLAB_FLOWS = [
    # --- 4 PURE ROCKSTAR-PROGRAMMED LIVE INTERACTION DUOS (100% Native Finger Mocap, 0 Fake Props!) ---
    {
        "slug": "prog_workshop_drill_hammer_putdown",
        "mode": "programmed_live",
        "intent": "safe_everyday_hoi:programmed_workshop_drill_hammer",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "a1_phase1_scen": (0x4EDF0519, "drill_wall"),
        "a2_phase1_scen": (0x9315BEAD, "hammer_wall"),
        "a1_phase2_scen": (0x99ABDB12, "carry_putdown_drill"),
        "a2_phase2_scen": (0x07402B8A, "carry_putdown_hammer"),
    },
    {
        "slug": "collab_cafe_coffee_ik_handover",
        "mode": "ik_handover",
        "intent": "safe_everyday_hoi:ik_cafe_coffee_handover",
        "stratum_1": "gloved_medical_food_service",
        "stratum_2": "elderly_seniors",
        "prop_cat": "drinkware",
        "archetype": "cylinder_wrap",
        "pickup_dict": "ambient@scenarios@carry@pickup@drink@onbar@female_a@average@base",
        "post_use_scen": (0x68AA60CB, "stand_drink"),
    },
    {
        "slug": "prog_warehouse_box_pickup_scan_putdown",
        "mode": "programmed_live",
        "intent": "safe_everyday_hoi:programmed_warehouse_logistics",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "cultural_skin_tone_everyday",
        "a1_phase1_scen": (0x779AF551, "carry_pickup_box"),
        "a2_phase1_scen": (0x06F53FB5, "scan_warehouse_box"),
        "a1_phase2_scen": (0x3B0545B0, "carry_putdown_box"),
        "a2_phase2_scen": (0xD5BA327D, "clipboard_inventory"),
    },
    {
        "slug": "collab_workshop_tool_ik_handover",
        "mode": "ik_handover",
        "intent": "safe_everyday_hoi:ik_gloved_tool_handover",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "prop_cat": "hand_tools",
        "archetype": "tool_handle",
        "pickup_dict": "ambient@scenarios@carry@pickup@drill@ground@male_a@average@base",
        "post_use_scen": (0x4EDF0519, "drill_wall"),
    },
    {
        "slug": "prog_cafe_drink_sandwich_bimanual",
        "mode": "programmed_live",
        "intent": "safe_everyday_hoi:programmed_cafe_bimanual_dining",
        "stratum_1": "gloved_medical_food_service",
        "stratum_2": "cultural_skin_tone_everyday",
        "a1_phase1_scen": (0xF65E45FB, "stand_drink_cellphone"),
        "a2_phase1_scen": (0xA399EA23, "stand_eat_sandwich"),
        "a1_phase2_scen": (0x08DA83F6, "carry_putdown_drink_table"),
        "a2_phase2_scen": (0x966B6182, "selfie_phone"),
    },
    {
        "slug": "collab_office_clipboard_ik_handover",
        "mode": "ik_handover",
        "intent": "safe_everyday_hoi:ik_office_clipboard_handover",
        "stratum_1": "cultural_skin_tone_everyday",
        "stratum_2": "body_morphology_diverse",
        "prop_cat": "office_stationery",
        "archetype": "palm_flat",
        "pickup_dict": "ambient@scenarios@carry@pickup@clipboard@male_a@average@base",
        "post_use_scen": (0xD5BA327D, "clipboard_inventory"),
    },
    {
        "slug": "prog_cleaning_spray_dustpan_mop_crew",
        "mode": "programmed_live",
        "intent": "safe_everyday_hoi:programmed_cleaning_crew_collab",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_medical_food_service",
        "a1_phase1_scen": (0x36D38CE5, "clean_counter_spraybottle"),
        "a2_phase1_scen": (0x5D59F505, "sweep_dustpan"),
        "a1_phase2_scen": (0x5A9D66A8, "carry_putdown_spraybottlerag"),
        "a2_phase2_scen": (0x2BAB131E, "mop_floor"),
    },
    {
        "slug": "collab_parcel_box_ik_handover",
        "mode": "ik_handover",
        "intent": "safe_everyday_hoi:ik_parcel_box_handover",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "fitness_athletes",
        "prop_cat": "boxes_bags_containers",
        "archetype": "bimanual_box",
        "pickup_dict": "ambient@scenarios@carry@pickup@box@1@male_a@average@base",
        "post_use_scen": (0x3B0545B0, "carry_putdown_box"),
    },
]


def pick_ped(rng: random.Random, preferred_stratum: str | None = None) -> dict:
    if preferred_stratum and PEDS_BY_STRATUM.get(preferred_stratum):
        return rng.choice(PEDS_BY_STRATUM[preferred_stratum])
    return rng.choice(PEDS_ALL)


def pick_prop(rng: random.Random, preferred_cat: str | None = None) -> dict:
    if preferred_cat and PROPS_BY_CAT.get(preferred_cat):
        return rng.choice(PROPS_BY_CAT[preferred_cat])
    return rng.choice(PROPS_ALL)


def attach_preset_for(prop: dict, bone: str = "SKEL_R_HAND") -> tuple[list[float], list[float]]:
    arch_name = prop.get("grasp_archetype", "cylinder_wrap")
    arch = GRASP_ARCH.get(arch_name, GRASP_ARCH["cylinder_wrap"])
    preset = arch["attach_presets"].get(bone) or arch["attach_presets"]["SKEL_R_HAND"]
    return list(preset["pos_offset_m"]), list(preset["rot_deg"])


def play_matched_prop_motion(rng: random.Random, actor: str, prop: dict, wait_frames: int = 28):
    """Play a semantically matched Rockstar-programmed carry/pickup/putdown clip for the given prop category."""
    cat = prop.get("category", "boxes_bags_containers")
    pool_dicts = CAT_TO_MATCHED_CLIPS.get(cat) or CARRY_DICTS
    dict_name = rng.choice(pool_dicts)
    short = dict_name.replace("ambient@scenarios@", "").replace("@base", "").replace("@", "_")[:32]
    return send_cmd({"cmd": "action", "actor": actor, "dict": dict_name, "clip": "base", "wait_frames": wait_frames}), f"clip:{short}"


def _decode_job(raw_seq_dir: Path, dst_root: Path, append_idx: bool, is_episode: bool, ep_mp4_path: Path | None, refresh_showcase: bool):
    t0 = time.time()
    s = process_sequence(raw_seq_dir, dst_root)
    if append_idx:
        append_index_rows(dst_root / raw_seq_dir.name)
    shutil.rmtree(raw_seq_dir, ignore_errors=True)
    if is_episode and ep_mp4_path is not None:
        try:
            build_episode_video(dst_root / raw_seq_dir.name, ep_mp4_path, fps=10.0)
        except Exception as e:
            print(f"  [WARN MP4] {raw_seq_dir.name}: {e}", flush=True)
    if refresh_showcase:
        subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
    s["decode_sec"] = round(time.time() - t0, 1)
    s["seq_name"] = raw_seq_dir.name
    return s


def run_collaborative_episode(idx: int, loc: dict, lt_name: str, rng: random.Random, pool, pending_futs: list, stats: dict):
    """Capture a full 47-52f authentic Rockstar-programmed task-flow or IK-converged two-person handover episode!"""
    flow = COLLAB_FLOWS[(idx // 2) % len(COLLAB_FLOWS)]
    ep_seq = f"v3ep{idx:03d}_{flow['slug']}_{lt_name}"
    if (HDD_EPISODES / ep_seq / "annotations").exists():
        return

    ped1 = pick_ped(rng, flow["stratum_1"])
    ped2 = pick_ped(rng, flow["stratum_2"])

    # Use strictly flat open venue (plaza/courtyard/park/warehouse/dock — zero stairs!)
    ep_loc = loc if loc.get("venue_category") in OPEN_VENUE_CATS else OPEN_COLLAB_LOCS[(idx // 2) % len(OPEN_COLLAB_LOCS)]
    if ep_loc["slug"] != loc["slug"]:
        send_cmd({"cmd": "teleport", "pos": list(ep_loc["pos"]), "use_pavement": True, "heading_deg": rng.choice([0.0, 90.0, 180.0, 270.0])}, timeout_s=120.0)

    send_cmd({"cmd": "clear_npcs"})
    send_cmd({"cmd": "hide_protagonist", "on": True})
    sep_x = 0.65 if flow["mode"] == "programmed_live" else 0.80
    sp1 = send_cmd({"cmd": "spawn", "role": "actor_1", "model": ped1["model_name"], "offset": [-sep_x, 1.30, 0.0], "heading_offset_deg": -80.0, "face_player": False})
    sp2 = send_cmd({"cmd": "spawn", "role": "actor_2", "model": ped2["model_name"], "offset": [sep_x + 0.08, 1.30, 0.0], "face_actor": "actor_1", "face_player": False})
    p1_z = (sp1.get("pos") or [0, 0, 0])[2]
    p2_z = (sp2.get("pos") or [0, 0, 0])[2]
    if abs(p1_z - p2_z) > 0.65:
        fb_loc = OPEN_COLLAB_LOCS[((idx // 2) + 3) % len(OPEN_COLLAB_LOCS)]
        ep_loc = fb_loc
        send_cmd({"cmd": "clear_npcs"})
        send_cmd({"cmd": "teleport", "pos": list(fb_loc["pos"]), "use_pavement": True, "heading_deg": 0.0}, timeout_s=120.0)
        send_cmd({"cmd": "hide_protagonist", "on": True})
        send_cmd({"cmd": "spawn", "role": "actor_1", "model": ped1["model_name"], "offset": [0.0, 0.90, 0.0], "heading_offset_deg": 0.0, "face_player": False})
        send_cmd({"cmd": "spawn", "role": "actor_2", "model": ped2["model_name"], "offset": [0.0, 2.35, 0.0], "face_actor": "actor_1", "face_player": False})
    send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 8})

    if flow["mode"] == "programmed_live":
        # === 100% PURE ROCKSTAR-PROGRAMMED LIVE INTERACTION MOTION (ENTER -> ACTIVE MANIP -> PUTDOWN, 0 FAKE PROPS!) ===
        h1a, s1a = flow["a1_phase1_scen"]
        h2a, s2a = flow["a2_phase1_scen"]
        h1b, s1b = flow["a1_phase2_scen"]
        h2b, s2b = flow["a2_phase2_scen"]
        print(f"  [V3.5 PROGRAMMED LIVE HOI] {ep_seq} @ {ep_loc['slug']} | A1={ped1['model_name']}({s1a}->{s1b}) + A2={ped2['model_name']}({s2a}->{s2b})", flush=True)

        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
            "azim": 20.0, "elev": 14.0, "dist": 2.25, "z_off": 0.14, "fov": 45.0,
            "cam_tag": "exo_prog_wide", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name,
        })
        # PHASE 1: Live Rockstar-programmed ENTER + prop spawn + finger wrap!
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"01_enter_{s1a}", "control_cmd": f"NATIVE_SCENARIO({s1a})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"01_enter_{s2a}", "control_cmd": f"NATIVE_SCENARIO({s2a})"})
        send_cmd({"cmd": "action", "actor": "actor_1", "scenario": h1a, "play_enter": True, "wait_frames": 0})
        send_cmd({"cmd": "action", "actor": "actor_2", "scenario": h2a, "play_enter": True, "wait_frames": 0})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_enter_grasp", "label": f"enter_{s1a}+{s2a}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 14, "stride_frames": 4, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 2: Closer framing on peak programmed hand-object manipulation!
        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "handover_mid", "focal_actor": "actor_1",
            "azim": 30.0, "elev": 12.0, "dist": 1.65, "z_off": 0.08, "fov": 43.0,
            "cam_tag": "exo_prog_close", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name,
        })
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"02_active_{s1a}", "control_cmd": f"ACTIVE_MANIP({s1a})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"02_active_{s2a}", "control_cmd": f"ACTIVE_MANIP({s2a})"})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_active_manip", "label": f"manip_{s1a}+{s2a}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 16, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 3: Programmed second-stage / PUTDOWN sequence!
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"03_putdown_{s1b}", "control_cmd": f"NATIVE_SCENARIO({s1b})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"03_putdown_{s2b}", "control_cmd": f"NATIVE_SCENARIO({s2b})"})
        send_cmd({"cmd": "action", "actor": "actor_1", "scenario": h1b, "play_enter": True, "wait_frames": 0})
        send_cmd({"cmd": "action", "actor": "actor_2", "scenario": h2b, "play_enter": True, "wait_frames": 0})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "03_putdown_finish", "label": f"putdown_{s1b}+{s2b}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 16, "stride_frames": 4, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 4: Synchronized EGO POV keyframe with pixel-exact depth-diff masks
        send_cmd({"cmd": "freeze", "on": True})
        send_cmd({"cmd": "cam", "mode": "ego", "actor": "actor_2", "lookat_actor": "actor_1", "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0, "cam_tag": "ego_partner", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name})
        send_cmd({"cmd": "shoot", "seq": ep_seq, "prefix": "04_ego_partner", "label": f"ego_{flow['slug']}", "masks": True, "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT)}, timeout_s=120.0)
        send_cmd({"cmd": "freeze", "on": False})
        send_cmd({"cmd": "hide_protagonist", "on": False})

    else:
        # === AUTHENTIC IK-CONVERGED + FINGER-CURLED TWO-PERSON PHYSICAL HANDOVER ===
        prop1 = pick_prop(rng, flow["prop_cat"])
        bone1 = "SKEL_R_HAND"
        bone2 = "SKEL_L_HAND"
        pos1, rot1 = attach_preset_for(prop1, bone1)
        pos2, rot2 = attach_preset_for(prop1, bone2)
        post_h, post_slug = flow["post_use_scen"]
        print(f"  [V3.5 IK HANDOVER] {ep_seq} @ {ep_loc['slug']} | A1={ped1['model_name']} -> A2={ped2['model_name']} | prop={prop1['model_name']} + IK + finger_grasp -> {post_slug}", flush=True)

        obj_resp = send_cmd({
            "cmd": "object", "prop_id": "main_prop", "model": prop1["model_name"],
            "attach_actor": "actor_1", "attach_bone": bone1, "attach_pos": pos1, "attach_rot": rot1,
        })
        if not obj_resp.get("ok"):
            fb_m = FALLBACK_VERIFIED_PROPS[(idx // 2) % len(FALLBACK_VERIFIED_PROPS)]
            prop1 = dict(prop1, model_name=fb_m)
            send_cmd({
                "cmd": "object", "prop_id": "main_prop", "model": fb_m,
                "attach_actor": "actor_1", "attach_bone": bone1, "attach_pos": pos1, "attach_rot": rot1,
            })
        # Anatomical 15-bone finger curl around prop handle!
        send_cmd({"cmd": "finger_grasp", "actor": "actor_1", "hand": "R", "archetype": flow["archetype"]})

        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
            "azim": 18.0, "elev": 15.0, "dist": 2.35, "z_off": 0.14, "fov": 46.0,
            "cam_tag": "exo_collab_flow", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name,
        })

        # PHASE 1: Programmed Pickup/Carry + Walk Approach
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "01_pickup_approach", "control_cmd": f"PICKUP+WALK_TO(actor_2,{prop1['model_name']})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "01_wait_ready", "control_cmd": "FACE(actor_1)"})
        send_cmd({"cmd": "action", "actor": "actor_1", "dict": flow["pickup_dict"], "clip": "base", "loop": False, "wait_frames": 10})
        send_cmd({"cmd": "walk_to", "actor": "actor_1", "target_actor": "actor_2", "stop_dist": 0.80, "speed": 1.05, "duration_ms": 2600, "wait_frames": 4})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_approach", "label": f"approach_{prop1['model_name']}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 12, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 2: Native PED::SET_IK_TARGET Arm Convergence onto the EXACT same handheld object!
        send_cmd({
            "cmd": "cam", "mode": "orbit", "center": "handover_mid", "focal_actor": "actor_1",
            "azim": 32.0, "elev": 13.0, "dist": 1.65, "z_off": 0.06, "fov": 43.0,
            "cam_tag": "exo_collab_mid", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name,
        })
        send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 5})
        send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 5})
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_ik_extend_handover", "control_cmd": f"SET_IK_TARGET(R->actor_2)+HOLD({prop1['model_name']})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_ik_reach_prop", "control_cmd": f"SET_IK_TARGET(L->main_prop)"})
        send_cmd({"cmd": "ik_reach", "actor": "actor_1", "arm": "R", "target_actor": "actor_2", "target_bone": "SKEL_SPINE3", "offset": [0.0, -0.22, 0.02], "blend_in_ms": 300, "blend_out_ms": 1400, "wait_frames": 2})
        send_cmd({"cmd": "ik_reach", "actor": "actor_2", "arm": "L", "target_prop": "main_prop", "offset": [0.0, 0.0, 0.0], "blend_in_ms": 300, "blend_out_ms": 1400, "wait_frames": 8})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_handover_ik", "label": f"ik_handover_{prop1['model_name']}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 10, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 3: Real Physical Transfer with Finger-Wrap Swap
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "03_release_retract", "control_cmd": "RELEASE_FINGERS+DETACH"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "03_receive_grasp", "control_cmd": f"TRANSFER_PROP({prop1['model_name']}->L)+FINGER_GRASP"})
        send_cmd({"cmd": "finger_grasp", "actor": "actor_1", "clear": True})
        send_cmd({"cmd": "transfer_prop", "prop_id": "main_prop", "to_actor": "actor_2", "to_bone": bone2, "attach_pos": pos2, "attach_rot": rot2})
        send_cmd({"cmd": "finger_grasp", "actor": "actor_2", "hand": "L", "archetype": flow["archetype"]})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "03_transferred", "label": f"received_{prop1['model_name']}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 10, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 4: Receiver transitions into REAL Rockstar-Programmed Manipulation Scenario!
        send_cmd({"cmd": "finger_grasp", "actor": "actor_2", "clear": True})
        send_cmd({"cmd": "detach_prop", "prop_id": "main_prop", "delete": True})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": f"04_native_{post_slug}", "control_cmd": f"NATIVE_SCENARIO({post_slug})"})
        send_cmd({"cmd": "action", "actor": "actor_2", "scenario": post_h, "play_enter": True, "wait_frames": 0})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "04_native_use", "label": f"native_{post_slug}", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "num_frames": 14, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # PHASE 5: Synchronized EGO POV of receiver
        send_cmd({"cmd": "freeze", "on": True})
        send_cmd({"cmd": "cam", "mode": "ego", "actor": "actor_2", "lookat_actor": "actor_1", "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0, "cam_tag": "ego_receiver", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name})
        send_cmd({"cmd": "shoot", "seq": ep_seq, "prefix": "05_ego_receiver", "label": f"ego_{flow['slug']}", "masks": True, "scene_tag": ep_loc["slug"], "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT)}, timeout_s=120.0)
        send_cmd({"cmd": "freeze", "on": False})
        send_cmd({"cmd": "hide_protagonist", "on": False})

    ep_mp4 = HDD_VIDEOS / f"{ep_seq}_multimodal.mp4"
    pending_futs.append(pool.submit(_decode_job, SCRATCH_ROOT / ep_seq, HDD_EPISODES, False, True, ep_mp4, True))
    stats["collab_episodes_done"] += 1


def main():
    ap = argparse.ArgumentParser(description="Leonida-4D v3 Diversity, Gloved Hands, Multi-Prop & Collab Task-Flow Daemon")
    ap.add_argument("--max-scenes", type=int, default=250)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=500.0)
    ap.add_argument("--seed", type=int, default=2026122803)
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
        "version": "v3_diverse_gloved_multiprop_collab",
        "state": "starting",
        "scenes_done": 0,
        "collab_episodes_done": 0,
        "macro_scans_done": 0,
        "hdris_done": 0,
        "gloved_actor_scenes": 0,
        "unique_props_used": [],
        "unique_peds_used": [],
        "total_frames_decoded": 0,
        "darner_restarts": 0,
        "target_scenes": args.max_scenes,
        "last_sequence": "",
        "hdd_free_gb": round(free_gb(HDD_ROOT), 1),
    }
    props_used_set = set()
    peds_used_set = set()
    t_start = time.time()

    def harvest_done(wait_all: bool = False):
        nonlocal pending_futs
        still = []
        for f in pending_futs:
            if wait_all or f.done():
                try:
                    res = f.result()
                    stats["total_frames_decoded"] += int(res.get("num_frames", 0))
                    print(
                        f"  [V3 DECODED->D:] {res['seq_name']}: {res['num_frames']}f ({res['decode_sec']}s CPU) | "
                        f"mask_px={res.get('total_mask_pixels', 0):,} | reproj={res.get('median_reproj_err_px')}px | "
                        f"cum_frames={stats['total_frames_decoded']}",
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
        stats["unique_props_used"] = sorted(list(props_used_set))
        stats["unique_peds_used"] = sorted(list(peds_used_set))
        stats["unique_props_count"] = len(props_used_set)
        stats["unique_peds_count"] = len(peds_used_set)
        stats["hdd_free_gb"] = round(free_gb(HDD_ROOT), 1)
        stats["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
        stats["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATUS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    consec_errors = 0
    try:
        darner.ensure_ready()
        write_status("running")

        for idx in range(args.start_index, args.start_index + args.max_scenes):
            if STOP_FILE.exists():
                print(f"[STOP] Detected {STOP_FILE}; draining decode queue cleanly.", flush=True)
                break
            fg = free_gb(HDD_ROOT)
            if fg < args.min_free_gb:
                print(f"[STOP] Free disk {fg:.1f} GB < {args.min_free_gb} GB.", flush=True)
                break

            harvest_done(wait_all=False)
            while len(pending_futs) >= 4:
                time.sleep(1.0)
                harvest_done(wait_all=False)

            loc = LOCATIONS_70[(idx - 1) % len(LOCATIONS_70)]
            lt_name, hour, minute, weather = LIGHTING_PRESETS[(idx - 1) % len(LIGHTING_PRESETS)]
            rig_name = "e01_04" if (idx % 2 == 1) else "cube15"
            rig = E01_04_RIG if rig_name == "e01_04" else CUBE15_RIG
            seq_name = f"v3_{idx:03d}_{loc['slug']}_{lt_name}_{rig_name}"

            if (HDD_DATASET / seq_name / "annotations").exists() and any((HDD_DATASET / seq_name / "annotations").glob("*.json")):
                print(f"[SKIP] {seq_name} exists, advancing.", flush=True)
                continue

            if consec_errors >= 2 or not darner.is_alive():
                print(f"[WATCHDOG] Restarting Darner (consec_errors={consec_errors})...", flush=True)
                darner.ensure_ready()
                consec_errors = 0

            print(f"\n=== [V3 {idx}/{args.start_index + args.max_scenes - 1}] {seq_name} ({loc['venue_category']}) | free={fg:.1f} GB ===", flush=True)
            t_sc = time.time()

            try:
                send_cmd({"cmd": "clear_npcs"})
                heading = rng.choice([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
                send_cmd({"cmd": "teleport", "pos": list(loc["pos"]), "use_pavement": True, "heading_deg": heading}, timeout_s=120.0)
                send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
                send_cmd({"cmd": "weather", "weather": weather, "freeze": True})

                # Clean 360° Linear HDRI every 6th scene
                if idx % 6 == 1:
                    hname = f"v3_{idx:03d}_{loc['slug']}_{lt_name}"
                    cm = send_cmd({"cmd": "shoot_cubemap", "name": hname, "height": 1.50, "raw_root": str(SCRATCH_ROOT)}, timeout_s=150.0)
                    if cm.get("ok"):
                        cube_dir = SCRATCH_ROOT / "hdris" / hname
                        stitch_one_hdri(cube_dir, HDD_HDRIS)
                        shutil.rmtree(cube_dir, ignore_errors=True)
                        stats["hdris_done"] += 1

                # === AXIS 1: Diverse Skin-Tone / Body-Morphology / Gloved Focal Actors (hide default protagonist 75% of time!) ===
                use_dual_custom = (idx % 4 != 0)
                roles = []
                if use_dual_custom:
                    send_cmd({"cmd": "hide_protagonist", "on": True})
                    # Guarantee at least 1 gloved ped on 60% of scenes + maximally diverse skin/age/build partner!
                    s1 = rng.choice(GLOVED_STRATA) if (idx % 5 in (1, 2, 3)) else rng.choice(DIVERSE_SKIN_STRATA)
                    s2 = rng.choice(DIVERSE_SKIN_STRATA) if s1 in GLOVED_STRATA else rng.choice(GLOVED_STRATA + DIVERSE_SKIN_STRATA)
                    p1, p2 = pick_ped(rng, s1), pick_ped(rng, s2)
                    sp1 = send_cmd({"cmd": "spawn", "role": "actor_1", "model": p1["model_name"], "offset": [-0.45, 1.35, 0.0], "heading_offset_deg": -75.0, "face_player": False})
                    sp2 = send_cmd({"cmd": "spawn", "role": "actor_2", "model": p2["model_name"], "offset": [0.55, 1.35, 0.0], "face_actor": "actor_1", "face_player": False})
                    if sp1.get("ok"):
                        roles.append("actor_1"); peds_used_set.add(p1["model_name"])
                    if sp2.get("ok"):
                        roles.append("actor_2"); peds_used_set.add(p2["model_name"])
                    if s1 in GLOVED_STRATA or s2 in GLOVED_STRATA:
                        stats["gloved_actor_scenes"] += 1
                    # Optional 3rd diverse bystander/co-worker
                    if idx % 2 == 0:
                        p3 = pick_ped(rng)
                        sp3 = send_cmd({"cmd": "spawn", "role": "actor_3", "model": p3["model_name"], "offset": [0.05, 2.25, 0.0], "face_actor": "actor_1", "face_player": False})
                        if sp3.get("ok"):
                            roles.append("actor_3"); peds_used_set.add(p3["model_name"])
                    if len(roles) >= 2:
                        send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 8})
                else:
                    send_cmd({"cmd": "hide_protagonist", "on": False})
                    roles = ["protagonist"]
                    for k, off in enumerate(([-0.55, 1.35, 0.0], [0.60, 1.30, 0.0])):
                        pk = pick_ped(rng, rng.choice(GLOVED_STRATA if k == 0 else DIVERSE_SKIN_STRATA))
                        spk = send_cmd({"cmd": "spawn", "role": f"actor_{k+2}", "model": pk["model_name"], "offset": off, "face_player": True})
                        if spk.get("ok"):
                            roles.append(f"actor_{k+2}"); peds_used_set.add(pk["model_name"])
                    stats["gloved_actor_scenes"] += 1

                focal = roles[0] if roles else "protagonist"

                # === AXIS 2 (v3.5 Authentic Programmed HOI): 80% Pure Rockstar-Programmed Prop Scenarios (ZERO static fake props!) + 20% Matched-Clip + Finger-Curl Custom Props ===
                use_native_programmed = (idx % 5 != 0)
                act_tags = []
                macro_label = "native_hoi"
                macro_cat = "programmed"
                macro_hand_bone = None

                if use_native_programmed:
                    chosen_scens = rng.sample(PROP_SCENARIOS_NATIVE, k=min(len(roles), len(PROP_SCENARIOS_NATIVE)))
                    for ri, r in enumerate(roles):
                        sc = chosen_scens[ri % len(chosen_scens)]
                        send_cmd({
                            "cmd": "set_intent", "actor": r,
                            "intent": f"safe_everyday_hoi:native_{sc['category']}_{sc['slug']}",
                            "task": seq_name, "sub_phase": f"native:{sc['slug']}",
                            "control_cmd": f"NATIVE_SCENARIO({sc['slug']},{sc['hash_hex']})",
                        })
                        res_a = send_cmd({
                            "cmd": "action", "actor": r, "scenario": int(sc["hash_int"]),
                            "play_enter": True, "wait_for_prop": True, "max_wait_frames": 135, "settle_frames": 30,
                        }, timeout_s=90.0)
                        nprop = res_a.get("native_prop") or sc["slug"]
                        props_used_set.add(str(nprop))
                        act_tags.append(f"nat:{sc['slug'][:18]}")
                        if ri == 0:
                            macro_label = str(nprop)
                            macro_cat = sc["category"][:12]
                else:
                    cat_list = list(PROPS_BY_CAT.keys())
                    chosen_cat1 = cat_list[(idx - 1) % len(cat_list)]
                    chosen_cat2 = cat_list[(idx + 3) % len(cat_list)]
                    prop_a = pick_prop(rng, chosen_cat1)
                    prop_b = pick_prop(rng, chosen_cat2)
                    bone_a = "SKEL_R_HAND" if (idx % 3 != 0) else "SKEL_L_HAND"
                    bone_b = "SKEL_L_HAND" if (idx % 2 == 0) else "SKEL_R_HAND"
                    pa_pos, pa_rot = attach_preset_for(prop_a, bone_a)
                    pb_pos, pb_rot = attach_preset_for(prop_b, bone_b)

                    send_cmd({
                        "cmd": "object", "prop_id": "prop_a", "model": prop_a["model_name"],
                        "attach_actor": focal, "attach_bone": bone_a, "attach_pos": pa_pos, "attach_rot": pa_rot,
                    })
                    send_cmd({"cmd": "finger_grasp", "actor": focal, "bone": bone_a, "archetype": prop_a.get("grasp_archetype", "cylinder_wrap")})
                    props_used_set.add(prop_a["model_name"])
                    macro_label = prop_a["model_name"]
                    macro_cat = prop_a["category"][:12]
                    macro_hand_bone = bone_a
                    if len(roles) >= 2:
                        send_cmd({
                            "cmd": "object", "prop_id": "prop_b", "model": prop_b["model_name"],
                            "attach_actor": roles[1], "attach_bone": bone_b, "attach_pos": pb_pos, "attach_rot": pb_rot,
                        })
                        send_cmd({"cmd": "finger_grasp", "actor": roles[1], "bone": bone_b, "archetype": prop_b.get("grasp_archetype", "cylinder_wrap")})
                        props_used_set.add(prop_b["model_name"])

                    for ri, r in enumerate(roles):
                        pr = prop_a if ri == 0 else prop_b
                        send_cmd({"cmd": "set_intent", "actor": r, "intent": f"safe_everyday_hoi:{pr['category']}_{pr['grasp_archetype']}", "task": seq_name, "sub_phase": pr["model_name"][:32], "control_cmd": f"FINGER_GRASP+MATCHED_CLIP({pr['model_name']})"})
                        _, tag = play_matched_prop_motion(rng, r, pr, wait_frames=40 if ri == len(roles) - 1 else 16)
                        act_tags.append(f"{pr['category'][:8]}:{tag[:18]}")
                action_label = "+".join(act_tags[:2])[:64]

                # Synchronized Multi-Agent EGO (2 diverse POVs) + Calibrated EXO Dome (8 views) + Ambient Crowd
                send_cmd({"cmd": "freeze", "on": True})
                ego_pairs = [(focal, roles[1] if len(roles) > 1 else None, f"ego01_{focal}")]
                if len(roles) >= 2:
                    ego_pairs.append((roles[1], focal, f"ego02_{roles[1]}"))
                for ego_act, tgt_act, etag in ego_pairs:
                    send_cmd({
                        "cmd": "cam", "mode": "ego", "actor": ego_act, "lookat_actor": tgt_act,
                        "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
                        "cam_tag": etag, "scene_tag": loc["slug"], "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "shoot", "seq": seq_name, "prefix": etag, "label": action_label,
                        "masks": True, "scene_tag": loc["slug"], "lighting_tag": lt_name,
                        "include_nearby_radius": 10.0, "max_nearby": 3, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=150.0)

                for v in rig:
                    send_cmd({
                        "cmd": "cam", "mode": "orbit", "center": "group" if v.get("center", "group") != "protagonist" else focal,
                        "focal_actor": focal,
                        "azim": v["azim"], "elev": v["elev"], "dist": v["dist"],
                        "z_off": v.get("z_off", 0.12), "fov": v["fov"], "roll_deg": v.get("roll", 0.0),
                        "cam_tag": v["tag"], "scene_tag": loc["slug"], "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "shoot", "seq": seq_name, "prefix": v["tag"], "label": action_label,
                        "masks": True, "scene_tag": loc["slug"], "lighting_tag": lt_name,
                        "include_nearby_radius": 10.0, "max_nearby": 3, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=150.0)

                # Every 2nd scene: 16-View <0.25mm/px Macro Close-Up Turntable auto-locked on active hand+native prop!
                if idx % 2 == 1:
                    mac_seq = f"v3mac_{idx:03d}_{loc['slug']}_{macro_cat}"
                    print(f"  [V3.5 MACRO 16-VIEW <0.25mm/px] {mac_seq} ({focal} active HOI: {macro_label})...", flush=True)
                    for mv in MACRO_16_VIEWS:
                        cam_payload = {
                            "cmd": "cam", "mode": "orbit", "center": "hand_object", "focal_actor": focal,
                            "azim": mv["azim"], "elev": mv["elev"], "dist": mv["dist"],
                            "z_off": 0.0, "fov": mv["fov"], "near_clip": mv["near_clip"],
                            "cam_tag": mv["tag"], "scene_tag": loc["slug"], "lighting_tag": lt_name,
                        }
                        if macro_hand_bone:
                            cam_payload["hand_bone"] = macro_hand_bone
                        send_cmd(cam_payload)
                        send_cmd({
                            "cmd": "shoot", "seq": mac_seq, "prefix": mv["tag"], "label": f"macro_{macro_label}",
                            "masks": False, "scene_tag": loc["slug"], "lighting_tag": lt_name,
                            "raw_root": str(SCRATCH_ROOT),
                        }, timeout_s=90.0)
                    pending_futs.append(pool.submit(_decode_job, SCRATCH_ROOT / mac_seq, HDD_MACRO, False, False, None, False))
                    stats["macro_scans_done"] += 1

                send_cmd({"cmd": "freeze", "on": False})
                send_cmd({"cmd": "hide_protagonist", "on": False})

                pending_futs.append(pool.submit(_decode_job, SCRATCH_ROOT / seq_name, HDD_DATASET, True, False, None, False))
                stats["scenes_done"] += 1
                stats["last_sequence"] = seq_name

                # === AXIS 3: Every 2nd scene, run a FULL 48-56f Two-Person Collaborative Task-Flow / Handover Episode -> MP4 + Desktop Showcase! ===
                if idx % 2 == 0:
                    run_collaborative_episode(idx, loc, lt_name, rng, pool, pending_futs, stats)

                consec_errors = 0
                print(f"  [V3 GPU DONE in {time.time()-t_sc:.1f}s] props={len(props_used_set)} peds={len(peds_used_set)} gloved_scenes={stats['gloved_actor_scenes']}", flush=True)
                write_status("running")

                if stats["scenes_done"] % 6 == 0:
                    subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)

            except Exception as e:
                import traceback
                consec_errors += 1
                print(f"  [WARN] V3 Scene {seq_name} error (#{consec_errors}): {e}", flush=True)
                traceback.print_exc()
                try:
                    send_cmd({"cmd": "freeze", "on": False}, timeout_s=10.0)
                    send_cmd({"cmd": "hide_protagonist", "on": False}, timeout_s=10.0)
                except Exception:
                    pass
                shutil.rmtree(SCRATCH_ROOT / seq_name, ignore_errors=True)
                time.sleep(2.0)

    finally:
        print("\n=== Draining v3 CPU decode queue & shutting down Darner cleanly ===", flush=True)
        harvest_done(wait_all=True)
        pool.shutdown(wait=True)
        darner.kill_residual()
        subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)
        write_status("completed")
        print(f"V3 MASSIVE CAPTURE COMPLETE: {json.dumps(stats, indent=2)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
