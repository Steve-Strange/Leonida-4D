#!/usr/bin/env python3
r"""
Leonida-4D v3 Massive Diversity, Gloved/Skin-Diverse Hands, Multi-Prop & Collaborative Task-Flow Capture Daemon.

Directly implements all 3 expansion priorities on top of .\data\leonida4d_hdd (14.7 TB free):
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
Graceful stop: create .\data\leonida4d_hdd\STOP_CAPTURE.txt anytime.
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

RC_ROOT = Path(r".\capture_runtime")
CATALOG_PATH = RC_ROOT / "leonida_v3_diversity_catalog.json"
OPEN_EXTRACTION = Path(r"..\extraction")
SCRATCH_ROOT = RC_ROOT / "raw_scratch"
HDD_ROOT = Path(r".\data\leonida4d_hdd")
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
    "dock_marina", "dock_cargo", "sports_park", "stadium", "farm_rural",
    "airport_terminal", "airport_hangar", "construction_site", "beach_market",
    "cafe_bistro", "warehouse", "warehouse_freight", "hotel",
}
OPEN_COLLAB_LOCS = [l for l in LOCATIONS_70 if l.get("venue_category") in OPEN_VENUE_CATS] or LOCATIONS_70
FALLBACK_VERIFIED_PROPS = [
    "prop_am_coffee_mokka_pot_01a", "prop_am_walkie_talkie_01a",
    "prop_am_tool_spanner_01a", "prop_am_book_architecture_01a", "prop_am_camera_video_01a",
]
SCENARIOS_59 = CAT["collaborative_tasks_and_animations"]["verified_prop_spawning_scenarios"]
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

# 6 End-to-End Multi-Stage Collaborative Task Flows (approach -> handover/transfer_prop -> shared-space co-work -> wrap-up)
COLLAB_FLOWS = [
    {
        "slug": "collab_parcel_box_handover",
        "intent": "safe_everyday_hoi:bimanual_parcel_handover",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "cultural_skin_tone_everyday",
        "prop_cat": "boxes_bags_containers",
        "archetype": "bimanual_box",
        "handover": True,
        "a1_work_scens": ["0x0640E99C", "0x3F26A639"],
        "a2_recv_scens": ["0xA98783F1", "0xD5BA327D"],
        "venue_hint": ("warehouse", "market", "dock", "plaza", "office"),
    },
    {
        "slug": "collab_gloved_workshop_tool_pass",
        "intent": "safe_everyday_hoi:gloved_workshop_tool_handover",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_trades_industrial",
        "prop_cat": "hand_tools",
        "archetype": "tool_handle",
        "handover": True,
        "a1_work_scens": ["0xE6B0D2C7", "0x538F9B3A"],
        "a2_recv_scens": ["0xD5BA327D", "0x671519D0"],
        "venue_hint": ("workshop", "garage", "construction", "boatworks"),
    },
    {
        "slug": "collab_cafe_drink_serve_and_sip",
        "intent": "safe_everyday_hoi:cafe_beverage_serve_handover",
        "stratum_1": "gloved_medical_food_service",
        "stratum_2": "elderly_seniors",
        "prop_cat": "drinkware",
        "archetype": "cylinder_wrap",
        "handover": True,
        "a1_work_scens": ["0x81C83F71", "0xA268B071"],
        "a2_recv_scens": ["0x81C83F71", "0xF7356024"],
        "venue_hint": ("cafe", "bakery", "bar", "hotel", "beach"),
    },
    {
        "slug": "collab_office_tablet_clipboard_review",
        "intent": "safe_everyday_hoi:shared_tablet_inspection",
        "stratum_1": "cultural_skin_tone_everyday",
        "stratum_2": "body_morphology_diverse",
        "prop_cat": "office_stationery",
        "archetype": "palm_flat",
        "handover": True,
        "a1_work_scens": ["0xD5BA327D", "0x671519D0"],
        "a2_recv_scens": ["0xA399EA23", "0xA98783F1"],
        "venue_hint": ("office", "bank", "hospital", "plaza", "airport"),
    },
    {
        "slug": "collab_shared_space_cleaning_team",
        "intent": "safe_everyday_hoi:shared_space_cleaning_collab",
        "stratum_1": "gloved_trades_industrial",
        "stratum_2": "gloved_medical_food_service",
        "prop_cat": "cleaning_garden",
        "archetype": "long_shaft",
        "handover": False,
        "a1_work_scens": ["0x9A81E04C", "0x54DA6F27"],
        "a2_recv_scens": ["0xC99F5F6D", "0x6886C0E5"],
        "venue_hint": ("park", "plaza", "hotel", "market", "laundromat"),
    },
    {
        "slug": "collab_gym_partner_hydrate_handover",
        "intent": "safe_everyday_hoi:gym_partner_bottle_handover",
        "stratum_1": "fitness_athletes",
        "stratum_2": "gloved_sports_riders_patrol",
        "prop_cat": "sports_recreation",
        "archetype": "cylinder_wrap",
        "handover": True,
        "a1_work_scens": ["0x240964F6", "0x966B6182"],
        "a2_recv_scens": ["0x81C83F71", "0xF7356024"],
        "venue_hint": ("gym", "beach", "park", "stadium"),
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


def play_random_active_motion(rng: random.Random, actor: str, prop: dict, wait_frames: int = 30):
    """Trigger real active arm/body motion matching the prop's grasp archetype (never static T-pose!)."""
    mode = rng.choice(["scenario", "carry_clip", "gesture"])
    if mode == "scenario" and SCENARIOS_59:
        sc = rng.choice(SCENARIOS_59)
        return send_cmd({"cmd": "action", "actor": actor, "scenario": int(sc["hash_int"]), "wait_frames": wait_frames}), f"scen:{sc['slug']}"
    if mode == "carry_clip" and CARRY_DICTS:
        d = rng.choice(CARRY_DICTS)
        dict_name = d["dict"] if isinstance(d, dict) else str(d)
        clip_name = d.get("clip", "base") if isinstance(d, dict) else "base"
        short = dict_name.replace("ambient@scenarios@", "").replace("@base", "").replace("@", "_")[:32]
        return send_cmd({"cmd": "action", "actor": actor, "dict": dict_name, "clip": clip_name, "wait_frames": wait_frames}), f"clip:{short}"
    if GESTURES_20:
        g = rng.choice(GESTURES_20)
        return send_cmd({"cmd": "action", "actor": actor, "dict": g["dict"], "clip": g["clip"], "wait_frames": wait_frames}), f"gest:{g['clip'][:24]}"
    return send_cmd({"cmd": "action", "actor": actor, "scenario": 0x966B6182, "wait_frames": wait_frames}), "scen:selfie"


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
    """Capture a full 48-56f two-person collaborative task flow with real walk-up, handover transfer_prop & shared work!"""
    flow = COLLAB_FLOWS[idx % len(COLLAB_FLOWS)]
    ep_seq = f"v3ep{idx:03d}_{flow['slug']}_{lt_name}"
    if (HDD_EPISODES / ep_seq / "annotations").exists():
        return

    ped1 = pick_ped(rng, flow["stratum_1"])
    ped2 = pick_ped(rng, flow["stratum_2"])
    prop1 = pick_prop(rng, flow["prop_cat"])
    prop2 = pick_prop(rng, "smartphones_tech" if flow["prop_cat"] != "smartphones_tech" else "office_stationery")
    bone1 = rng.choice(["SKEL_R_HAND", "SKEL_L_HAND"])
    bone2 = "SKEL_R_HAND" if bone1 == "SKEL_L_HAND" else rng.choice(["SKEL_R_HAND", "SKEL_L_HAND"])
    pos1, rot1 = attach_preset_for(prop1, bone1)
    pos2, rot2 = attach_preset_for(prop1, bone2)

    # Use wide open venue for unobstructed two-person walking approach + handover framing!
    ep_loc = loc if loc.get("venue_category") in OPEN_VENUE_CATS else OPEN_COLLAB_LOCS[idx % len(OPEN_COLLAB_LOCS)]
    if ep_loc["slug"] != loc["slug"]:
        send_cmd({"cmd": "teleport", "pos": list(ep_loc["pos"]), "use_pavement": True, "heading_deg": rng.choice([0.0, 90.0, 180.0, 270.0])}, timeout_s=120.0)

    print(f"  [V3 COLLAB TASK FLOW] {ep_seq} @ {ep_loc['slug']} | A1={ped1['model_name']}({ped1['stratum']}) -> A2={ped2['model_name']}({ped2['stratum']}) | prop={prop1['model_name']} ({bone1}->{bone2})", flush=True)

    send_cmd({"cmd": "clear_npcs"})
    send_cmd({"cmd": "hide_protagonist", "on": True})
    # Spawn two diverse/gloved focal actors 1.85m apart facing each other on verified flat ground!
    sp1 = send_cmd({"cmd": "spawn", "role": "actor_1", "model": ped1["model_name"], "offset": [-0.80, 1.30, 0.0], "heading_offset_deg": -90.0, "face_player": False})
    sp2 = send_cmd({"cmd": "spawn", "role": "actor_2", "model": ped2["model_name"], "offset": [0.90, 1.30, 0.0], "face_actor": "actor_1", "face_player": False})
    p1_z = (sp1.get("pos") or [0, 0, 0])[2]
    p2_z = (sp2.get("pos") or [0, 0, 0])[2]
    if abs(p1_z - p2_z) > 1.0:
        # Fallback: re-teleport to guaranteed-open plaza & respawn inline on flat sidewalk
        fb_loc = OPEN_COLLAB_LOCS[(idx + 3) % len(OPEN_COLLAB_LOCS)]
        ep_loc = fb_loc
        send_cmd({"cmd": "clear_npcs"})
        send_cmd({"cmd": "teleport", "pos": list(fb_loc["pos"]), "use_pavement": True, "heading_deg": 0.0}, timeout_s=120.0)
        send_cmd({"cmd": "hide_protagonist", "on": True})
        send_cmd({"cmd": "spawn", "role": "actor_1", "model": ped1["model_name"], "offset": [0.0, 0.90, 0.0], "heading_offset_deg": 0.0, "face_player": False})
        send_cmd({"cmd": "spawn", "role": "actor_2", "model": ped2["model_name"], "offset": [0.0, 2.55, 0.0], "face_actor": "actor_1", "face_player": False})
    send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 10})

    # Attach real physical prop1 to Actor 1's hand (auto-fallback to verified prop if model fails to stream!)
    obj_resp = send_cmd({
        "cmd": "object", "prop_id": "main_prop", "model": prop1["model_name"],
        "attach_actor": "actor_1", "attach_bone": bone1, "attach_pos": pos1, "attach_rot": rot1,
    })
    if not obj_resp.get("ok"):
        fb_m = FALLBACK_VERIFIED_PROPS[idx % len(FALLBACK_VERIFIED_PROPS)]
        print(f"  [INFO] Fallback prop {prop1['model_name']} -> {fb_m}", flush=True)
        prop1 = dict(prop1, model_name=fb_m)
        send_cmd({
            "cmd": "object", "prop_id": "main_prop", "model": fb_m,
            "attach_actor": "actor_1", "attach_bone": bone1, "attach_pos": pos1, "attach_rot": rot1,
        })
    if not flow["handover"]:
        p2_pos, p2_rot = attach_preset_for(prop2, "SKEL_R_HAND")
        r2 = send_cmd({
            "cmd": "object", "prop_id": "partner_prop", "model": prop2["model_name"],
            "attach_actor": "actor_2", "attach_bone": "SKEL_R_HAND", "attach_pos": p2_pos, "attach_rot": p2_rot,
        })
        if not r2.get("ok"):
            fb_m2 = FALLBACK_VERIFIED_PROPS[(idx + 1) % len(FALLBACK_VERIFIED_PROPS)]
            send_cmd({
                "cmd": "object", "prop_id": "partner_prop", "model": fb_m2,
                "attach_actor": "actor_2", "attach_bone": "SKEL_R_HAND", "attach_pos": p2_pos, "attach_rot": p2_rot,
            })

    # Frame unobstructed tracking camera on the duo
    send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "duo", "focal_actor": "actor_1",
        "azim": 18.0, "elev": 15.0, "dist": 2.45, "z_off": 0.14, "fov": 46.0,
        "cam_tag": "exo_collab_flow", "scene_tag": ep_loc["slug"], "lighting_tag": lt_name,
    })

    # PHASE 1: Approach & Carry (Actor 1 carries prop1 & walks toward Actor 2!)
    send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "01_carry_approach", "control_cmd": f"WALK_TO(actor_2)+HOLD({prop1['model_name']})"})
    send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "01_wait_ready", "control_cmd": f"FACE(actor_1)"})
    send_cmd({"cmd": "walk_to", "actor": "actor_1", "target_actor": "actor_2", "stop_dist": 0.92, "speed": 1.10, "duration_ms": 2800, "wait_frames": 4})
    send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "01_approach", "label": f"approach_{prop1['model_name']}", "scene_tag": loc["slug"], "lighting_tag": lt_name, "num_frames": 14, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

    # Re-center closer on active handover/collab zone!
    send_cmd({
        "cmd": "cam", "mode": "orbit", "center": "handover_mid", "focal_actor": "actor_1",
        "azim": 32.0, "elev": 14.0, "dist": 1.75, "z_off": 0.05, "fov": 44.0,
        "cam_tag": "exo_collab_mid", "scene_tag": loc["slug"], "lighting_tag": lt_name,
    })

    # PHASE 2: Reach / Handover Contact Peak (or Shared-Space Simultaneous Co-Work!)
    send_cmd({"cmd": "action", "actor": "actor_1", "face_actor": "actor_2", "wait_frames": 6})
    send_cmd({"cmd": "action", "actor": "actor_2", "face_actor": "actor_1", "wait_frames": 6})
    if flow["handover"]:
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_extend_handover", "control_cmd": f"EXTEND_ARM+HANDOVER({prop1['model_name']})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_reach_receive", "control_cmd": f"REACH_RECEIVE({prop1['model_name']})"})
        # Reach arms forward via gesture clips + additive arm reach
        if GESTURES_20:
            g1, g2 = rng.sample(GESTURES_20, k=min(2, len(GESTURES_20)))
            send_cmd({"cmd": "action", "actor": "actor_1", "dict": g1["dict"], "clip": g1["clip"], "wait_frames": 8})
            send_cmd({"cmd": "action", "actor": "actor_2", "dict": g2["dict"], "clip": g2["clip"], "wait_frames": 8})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_handover_pre", "label": f"handover_contact_{prop1['model_name']}", "scene_tag": loc["slug"], "lighting_tag": lt_name, "num_frames": 10, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

        # REAL IN-ENGINE PHYSICAL PROP TRANSFER: Detach from Actor 1 -> Attach to Actor 2!
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "03_release_after_transfer", "control_cmd": "DETACH_PROP(main_prop)"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "03_receive_and_use", "control_cmd": f"TRANSFER_PROP({prop1['model_name']}->{bone2})"})
        send_cmd({"cmd": "transfer_prop", "prop_id": "main_prop", "to_actor": "actor_2", "to_bone": bone2, "attach_pos": pos2, "attach_rot": rot2})
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "03_transferred", "label": f"received_{prop1['model_name']}", "scene_tag": loc["slug"], "lighting_tag": lt_name, "num_frames": 12, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)
    else:
        send_cmd({"cmd": "set_intent", "actor": "actor_1", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_shared_space_work", "control_cmd": f"COWORK({prop1['model_name']})"})
        send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "02_shared_space_assist", "control_cmd": f"COWORK({prop2['model_name']})"})
        play_random_active_motion(rng, "actor_1", prop1, wait_frames=12)
        play_random_active_motion(rng, "actor_2", prop2, wait_frames=12)
        send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "02_cowork", "label": f"cowork_{prop1['model_name']}", "scene_tag": loc["slug"], "lighting_tag": lt_name, "num_frames": 18, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

    # PHASE 3: Post-Transfer Use / Collaborative Completion!
    send_cmd({"cmd": "set_intent", "actor": "actor_2", "intent": flow["intent"], "task": ep_seq, "sub_phase": "04_use_manipulate", "control_cmd": f"USE_PROP({prop1['model_name']})"})
    play_random_active_motion(rng, "actor_2", prop1, wait_frames=12)
    send_cmd({"cmd": "shoot_burst", "seq": ep_seq, "prefix": "04_complete", "label": f"complete_{prop1['model_name']}", "scene_tag": loc["slug"], "lighting_tag": lt_name, "num_frames": 12, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT)}, timeout_s=180.0)

    # Synchronized EGO POV keyframe of the receiver + Macro close-up before unfreezing!
    send_cmd({"cmd": "freeze", "on": True})
    send_cmd({"cmd": "cam", "mode": "ego", "actor": "actor_2", "lookat_actor": "actor_1", "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0, "cam_tag": "ego_receiver", "scene_tag": loc["slug"], "lighting_tag": lt_name})
    send_cmd({"cmd": "shoot", "seq": ep_seq, "prefix": "05_ego_receiver", "label": f"ego_{flow['slug']}", "masks": True, "scene_tag": loc["slug"], "lighting_tag": lt_name, "raw_root": str(SCRATCH_ROOT)}, timeout_s=120.0)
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

                # === AXIS 2: Explicitly Attach 1-2 Diverse Safe Everyday Props (6 Grip Archetypes, L & R Hands!) + Trigger Actions! ===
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
                props_used_set.add(prop_a["model_name"])
                if len(roles) >= 2:
                    send_cmd({
                        "cmd": "object", "prop_id": "prop_b", "model": prop_b["model_name"],
                        "attach_actor": roles[1], "attach_bone": bone_b, "attach_pos": pb_pos, "attach_rot": pb_rot,
                    })
                    props_used_set.add(prop_b["model_name"])

                act_tags = []
                for ri, r in enumerate(roles):
                    pr = prop_a if ri == 0 else prop_b
                    send_cmd({"cmd": "set_intent", "actor": r, "intent": f"safe_everyday_hoi:{pr['category']}_{pr['grasp_archetype']}", "task": seq_name, "sub_phase": pr["model_name"][:32], "control_cmd": f"HOLD({pr['model_name']},{bone_a if ri==0 else bone_b})+ACT"})
                    _, tag = play_random_active_motion(rng, r, pr, wait_frames=45 if ri == len(roles) - 1 else 16)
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

                # Every 2nd scene: 16-View <0.25mm/px Macro Close-Up Turntable on the diverse/gloved focal hand + prop!
                if idx % 2 == 1:
                    mac_seq = f"v3mac_{idx:03d}_{loc['slug']}_{prop_a['category'][:12]}"
                    print(f"  [V3 MACRO 16-VIEW <0.25mm/px] {mac_seq} ({focal} holding {prop_a['model_name']} in {bone_a})...", flush=True)
                    for mv in MACRO_16_VIEWS:
                        send_cmd({
                            "cmd": "cam", "mode": "orbit", "center": "hand_object", "focal_actor": focal,
                            "hand_bone": bone_a,
                            "azim": mv["azim"], "elev": mv["elev"], "dist": mv["dist"],
                            "z_off": 0.0, "fov": mv["fov"], "near_clip": mv["near_clip"],
                            "cam_tag": mv["tag"], "scene_tag": loc["slug"], "lighting_tag": lt_name,
                        })
                        send_cmd({
                            "cmd": "shoot", "seq": mac_seq, "prefix": mv["tag"], "label": f"macro_{prop_a['model_name']}",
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
