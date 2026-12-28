#!/usr/bin/env python3
r"""
Continuous Large-Scale GTA VI Multi-View Multi-Agent Data Capture Daemon -> ./data/leonida4d_hdd (16 TB HDD).

Features:
  - Uses fast NVMe scratch (.\capture_runtime\raw_scratch) per scene,
    decodes all 10 modalities directly to .\data\leonida4d_hdd\dataset\<seq>\, then purges scratch
    so NVMe stays clean while 16 TB HDD stores thousands of high-diversity 1080p multi-modal frames.
  - Cycles across 30+ verified dry Leonida landmarks (Vice Beach, Downtown, Little Cuba, Port Gellhorn,
    Key Lento, Ambrosia, Gyms, Hotels, Plazas) with nav.pavement dry-ground snap.
  - Cycles across 7 lighting/weather regimes (Sunrise, Midday, Afternoon, Overcast, Golden Hour, Neon Night, Rain).
  - Mirrors REAL HandRender calibrated E01-04 & Cube 1.5 camera rigs (azimuth/elev/roll) +
    CS2-25K-style Synchronized Multi-Agent EGO POVs + ambient street crowd (nearby_actors)!
  - Captures dynamic continuous bursts (Optical Flow + 58-joint SMPL-X motion export) & 360° Linear HDRIs!
  - Clean graceful stop: create .\data\leonida4d_hdd\STOP_CAPTURE.txt or wait for --max-scenes.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from agent_director import send_cmd, IPC_DIR
from process_dataset import process_sequence
from stitch_cubemap_hdri import stitch_one_hdri

RC_ROOT = Path(r".\capture_runtime")
SCRATCH_ROOT = RC_ROOT / "raw_scratch"
HDD_ROOT = Path(r".\data\leonida4d_hdd")
HDD_DATASET = HDD_ROOT / "dataset"
HDD_HDRIS = HDD_ROOT / "hdris"
STOP_FILE = HDD_ROOT / "STOP_CAPTURE.txt"
STATUS_FILE = HDD_ROOT / "continuous_status.json"
INDEX_FILE = HDD_DATASET / "continuous_index.jsonl"
READY_FILE = IPC_DIR / "agent_ready.txt"

# 30 diverse dry Leonida landmarks extracted from ViceMenu.asi
SCENE_LANDMARKS = [
    ("vice_surf_mart",      (1942.3, 1310.8,  4.8)),
    ("vice_boardwalk",      (1915.8,  574.8,  3.5)),
    ("vice_albany_strip",   (1928.7, 1820.9,  7.5)),
    ("vice_annabelle",      (1772.4, -201.4,  8.7)),
    ("vice_ayoka_ave",      (1658.7, 1340.8,  3.2)),
    ("vice_ajax_gym",       (1407.9, 1776.2,  7.4)),
    ("vice_524_offices",    (1541.0, 1761.6,  5.1)),
    ("vice_acpc_plaza",     (1763.2,  905.7,  4.0)),
    ("vice_aichi_north",    (1470.9, 2609.4,  4.6)),
    ("vice_ardler_house",   (1438.6, 2111.1,  5.0)),
    ("vice_alpha_sports",   (1815.0, 1314.5,  4.0)),
    ("vice_aural_corner",   (1576.8,  512.5,  3.6)),
    ("downtown_alpha",      (  12.2, 2336.5,  3.7)),
    ("downtown_arcadia",    (-624.0,   71.5,  3.0)),
    ("downtown_glitters",   (-304.3,   93.2,  4.3)),
    ("downtown_archipelago",(-454.8, 1177.3,  3.4)),
    ("downtown_alderney",   (-422.5,  867.8,  5.2)),
    ("downtown_aurum",      (-658.3, -822.2,  4.6)),
    ("littlecuba_cafe",     (-1228.2, 218.2,  2.6)),
    ("littlecuba_thrift",   (-1017.1, 1430.0, 4.7)),
    ("littlecuba_zolas",    (-941.2, 1307.3,  4.0)),
    ("littlecuba_allapattah",(-1421.1, 799.3, 4.6)),
    ("littlecuba_aguilar",  (-1383.3,-448.3,  4.5)),
    ("stadium_aqua",        ( 597.2,-1856.6,  2.3)),
    ("keylento_247",        (-2005.4,-5353.8, 8.0)),
    ("keylento_north_247",  (-2232.5,-3188.1,10.1)),
    ("portgellhorn_fusion", (-6324.9, 3294.2, 5.4)),
    ("portgellhorn_pawn",   (-6367.5, 3847.2,17.9)),
    ("ambrosia_raceway",    (-2978.9, 4638.7,25.7)),
    ("airport_vcia",        (-1715.8,-1020.1, 2.8)),
]

# 7 diverse lighting/weather presets
LIGHTING_PRESETS = [
    ("sunrise_warm",        7, 30, "EXTRASUNNY"),
    ("midday_harsh",       12, 30, "EXTRASUNNY"),
    ("afternoon_clear",    15, 15, "SUNNY"),
    ("overcast_diffuse",   16,  0, "OVERCAST"),
    ("golden_backlight",   18, 15, "CLOUDS"),
    ("neon_night",         22, 30, "CLEAR"),
    ("rain_wet_reflect",   14,  0, "RAIN"),
]

# Real HandRender calibrated camera rigs (adapted to 2.6-3.6m multi-person radius)
E01_04_RIG = [
    {"tag": "e01_c21_front_mid",       "azim": -14.0, "elev": 27.7, "dist": 3.2, "fov": 47.5, "roll":  -4.2},
    {"tag": "e01_c49_front_right_hi",  "azim":  15.9, "elev": 45.5, "dist": 3.5, "fov": 47.2, "roll": -12.7},
    {"tag": "e01_c05_left_side",       "azim": -90.7, "elev": 35.3, "dist": 3.4, "fov": 47.6, "roll":  15.3},
    {"tag": "e01_c62_rear_right_low",  "azim": 109.8, "elev": 19.7, "dist": 3.3, "fov": 47.2, "roll": -15.5},
    {"tag": "e01_c17_rear_left_low",   "azim":-169.2, "elev": 15.8, "dist": 3.3, "fov": 47.6, "roll":   7.8},
    {"tag": "e01_c45_rear_right_vlow", "azim": 147.3, "elev": 10.2, "dist": 3.3, "fov": 47.4, "roll":   0.0},
    {"tag": "e01_c25_overhead_fl",     "azim": -30.6, "elev": 68.0, "dist": 3.6, "fov": 47.2, "roll":  20.0},
    {"tag": "e01_c64_overhead_r",      "azim":  61.2, "elev": 68.0, "dist": 3.6, "fov": 47.3, "roll":  -2.0},
]

CUBE15_RIG = [
    {"tag": "c15_c32_front_ulow",      "azim":   7.0, "elev":  5.5, "dist": 2.6, "fov": 52.0, "roll":   5.3},
    {"tag": "c15_c36_fl_ulow",         "azim": -38.3, "elev":  3.1, "dist": 2.9, "fov": 52.0, "roll":  19.0},
    {"tag": "c15_c43_fr_mid",          "azim":  33.4, "elev": 34.6, "dist": 3.2, "fov": 52.0, "roll": -14.7},
    {"tag": "c15_c60_left_low",        "azim": -69.8, "elev": 19.7, "dist": 2.9, "fov": 52.0, "roll": -22.7},
    {"tag": "c15_c58_right_roll36",    "azim":  76.8, "elev": 36.6, "dist": 2.9, "fov": 52.0, "roll":  36.5},
    {"tag": "c15_c26_rear_r_hi",       "azim": 134.0, "elev": 48.2, "dist": 3.2, "fov": 52.0, "roll":  14.1},
    {"tag": "c15_close_handface",      "azim":  18.0, "elev": 16.0, "dist": 1.45,"fov": 42.0, "roll":   0.0, "z_off": 0.38, "center": "protagonist"},
    {"tag": "c15_rear_occ_edge",       "azim": 192.0, "elev": 12.0, "dist": 1.40,"fov": 40.0, "roll":   0.0, "z_off": 0.48, "center": "protagonist"},
]

PED_PATTERNS = [
    "tourist", "beachpop", "streetwear", "nightlife", "privatesecurity",
    "basketball", "countryclub", "trailerpark", "hotelstaff", "casual",
    "a_f_y_", "a_m_y_", "a_f_o_", "a_m_o_",
]

ACTIONS = [
    {"type": "clip", "dict": "ambient@scenarios@stand@dance@hiphop@high@male_a@average@base", "clip": "base", "name": "dance_hi_m"},
    {"type": "clip", "dict": "ambient@scenarios@stand@dance@hiphop@med@male_a@average@base", "clip": "base", "name": "dance_med_m"},
    {"type": "clip", "dict": "ambient@scenarios@stand@dance@hiphop@med@female_a@average@base", "clip": "base", "name": "dance_med_f"},
    {"type": "clip", "dict": "ambient@scenarios@lean@bar@front@dance@rock@med@female_a@average@base", "clip": "base", "name": "dance_rock_f"},
    {"type": "scen", "hash": 0x966B6182, "name": "selfie_phone"},
    {"type": "scen", "hash": 0xF7356024, "name": "camera_phone"},
    {"type": "scen", "hash": 0x240964F6, "name": "arms_crossed"},
    {"type": "scen", "hash": 0x42ABB12B, "name": "squat_ground"},
]

# Auto-load the full 1,645-clip GTA VI Interaction Atlas (grasp/carry/box/drill/drink/phone/sports/social)!
ATLAS_PATH = RC_ROOT / "gta6_interaction_atlas.json"
if ATLAS_PATH.exists():
    try:
        _atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
        for _bucket, _clips in _atlas.get("hoi_clip_buckets", {}).items():
            for _d in _clips[:35]:
                _short = _d.replace("ambient@scenarios@", "").replace("@base", "").replace("@", "_")[:38]
                ACTIONS.append({"type": "clip", "dict": _d, "clip": "base", "name": f"{_bucket}:{_short}", "bucket": _bucket})
    except Exception:
        pass


def free_gb(path: Path) -> float:
    return shutil.disk_usage(str(path)).free / (1024 ** 3)


def wait_agent_ready(timeout_s: float = 180.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if READY_FILE.exists():
            time.sleep(2.0)
            try:
                st = send_cmd({"cmd": "status"}, timeout_s=30.0)
                if st.get("ok"):
                    return st
            except Exception:
                pass
        time.sleep(2.0)
    raise TimeoutError("GTA VI Agent Director did not become ready")


def apply_action(actor: str, act: dict, wait_frames: int = 25):
    if act["type"] == "clip":
        return send_cmd({"cmd": "action", "actor": actor, "dict": act["dict"], "clip": act["clip"], "wait_frames": wait_frames})
    return send_cmd({"cmd": "action", "actor": actor, "scenario": act["hash"], "wait_frames": wait_frames})


def append_index_rows(out_seq: Path):
    ann_dir = out_seq / "annotations"
    rows = []
    for ap_f in sorted(ann_dir.glob("*.json")):
        a = json.loads(ap_f.read_text(encoding="utf-8"))
        primary = [x for x in a.get("actors", []) if int(x.get("instance_id", 0)) < 100]
        rows.append({
            "sequence": a["sequence"],
            "frame_id": a["frame_id"],
            "scene_tag": a.get("scene_tag", ""),
            "lighting_tag": a.get("lighting_tag", ""),
            "action": a.get("action", ""),
            "cam_type": a.get("camera", {}).get("cam_type", "exo"),
            "cam_tag": a.get("camera", {}).get("cam_tag", "exo"),
            "num_actors": len(primary),
            "has_instance_mask": bool(a["files"].get("instance_mask_png")),
            "has_hand_mask": bool(a["files"].get("hand_mask_png")),
            "has_depth": bool(a["files"].get("depth_npy")),
            "has_normal": bool(a["files"].get("normal_npy")),
            "has_flow": bool(a["files"].get("flow_npy")),
            "annotation_rel": f"{out_seq.name}/annotations/{ap_f.name}",
            "rgb_rel": f"{out_seq.name}/{a['files']['rgb']}",
        })
    with open(INDEX_FILE, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="Continuous GTA VI Multi-View Data Collector -> D:\\GTA6-MV-Bench")
    ap.add_argument("--max-scenes", type=int, default=30, help="Number of diverse scenes to capture this run")
    ap.add_argument("--min-free-gb", type=float, default=500.0, help="Stop cleanly if D: free space drops below this")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--launch-darner", action="store_true", help="Launch run_capture.ps1 -AgentMode automatically")
    args = ap.parse_args()

    HDD_DATASET.mkdir(parents=True, exist_ok=True)
    HDD_HDRIS.mkdir(parents=True, exist_ok=True)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    if STOP_FILE.exists():
        STOP_FILE.unlink()

    darner_proc = None
    if args.launch_darner:
        print("Launching GTA VI in isolated Agent Mode (normal game & saves untouched)...", flush=True)
        darner_proc = subprocess.Popen([
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(RC_ROOT / "run_capture.ps1"), "-AgentMode"
        ])

    wait_agent_ready()
    print(f"GTA VI Agent Director READY! Target: {args.max_scenes} scenes -> {HDD_DATASET} (free={free_gb(HDD_ROOT):.1f} GB)", flush=True)

    rng = random.Random(args.seed)
    total_frames = 0
    total_hdris = 0
    scenes_done = 0
    t_start = time.time()

    try:
        for idx in range(args.start_index, args.start_index + args.max_scenes):
            if STOP_FILE.exists():
                print(f"[STOP] Detected {STOP_FILE}; stopping cleanly.", flush=True)
                break
            fg = free_gb(HDD_ROOT)
            if fg < args.min_free_gb:
                print(f"[STOP] Free disk {fg:.1f} GB < {args.min_free_gb} GB; stopping cleanly.", flush=True)
                break

            lm_name, lm_pos = SCENE_LANDMARKS[(idx - 1) % len(SCENE_LANDMARKS)]
            lt_name, hour, minute, weather = LIGHTING_PRESETS[(idx - 1) % len(LIGHTING_PRESETS)]
            rig_name = "e01_04" if (idx % 2 == 1) else "cube15"
            rig = E01_04_RIG if rig_name == "e01_04" else CUBE15_RIG
            seq_name = f"c{idx:03d}_{lm_name}_{lt_name}_{rig_name}"

            # Skip if already captured in a prior run (resume-safe!)
            if (HDD_DATASET / seq_name / "annotations").exists() and any((HDD_DATASET / seq_name / "annotations").glob("*.json")):
                print(f"[SKIP] {seq_name} already exists on D:, advancing.", flush=True)
                continue

            print(f"\n=== [{idx}/{args.start_index + args.max_scenes - 1}] {seq_name} | rig={rig_name} | free={fg:.1f} GB ===", flush=True)
            t_sc = time.time()

            try:
                send_cmd({"cmd": "clear_npcs"})
                heading = rng.choice([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0])
                tp = send_cmd({"cmd": "teleport", "pos": list(lm_pos), "use_pavement": True, "heading_deg": heading}, timeout_s=120.0)
                send_cmd({"cmd": "clock", "hour": hour, "minute": minute, "pause": True})
                send_cmd({"cmd": "weather", "weather": weather, "freeze": True})

                # Every 5th scene: capture a clean 360-degree linear .hdr HDRI before spawning cast!
                if idx % 5 == 1:
                    hname = f"cont_{idx:03d}_{lm_name}_{lt_name}"
                    cm = send_cmd({"cmd": "shoot_cubemap", "name": hname, "height": 1.50, "raw_root": str(SCRATCH_ROOT)}, timeout_s=150.0)
                    if cm.get("ok"):
                        cube_dir = SCRATCH_ROOT / "hdris" / hname
                        stitch_one_hdri(cube_dir, HDD_HDRIS)
                        shutil.rmtree(cube_dir, ignore_errors=True)
                        total_hdris += 1

                # Spawn 2 to 4 diverse NPCs in natural social formations
                n_npcs = rng.choice([2, 2, 3])
                offsets_pool = [
                    [-0.60, 1.35, 0.0],
                    [ 0.65, 1.30, 0.0],
                    [ 0.00, 2.15, 0.0],
                ]
                pats = rng.sample(PED_PATTERNS, k=n_npcs)
                roles = ["protagonist"]
                for k in range(n_npcs):
                    role = f"npc_{k + 2}"
                    sp = send_cmd({
                        "cmd": "spawn", "role": role, "pattern": pats[k],
                        "offset": offsets_pool[k], "face_player": True,
                    })
                    if sp.get("ok"):
                        roles.append(role)

                # Assign diverse actions from the full GTA VI Interaction Atlas (+ weapon/reload & melee combat!)
                is_combat = (idx % 6 == 0 and len(roles) >= 2)
                is_weapon = (idx % 5 == 0)
                act_tags = []
                if is_combat:
                    send_cmd({"cmd": "set_intent", "actor": "protagonist", "intent": "melee_combat", "task": seq_name, "sub_phase": "melee_strike", "control_cmd": "TASK_COMBAT_PED(unarmed)"})
                    send_cmd({"cmd": "action", "actor": roles[1], "combat_target": "protagonist", "wait_frames": 5})
                    send_cmd({"cmd": "action", "actor": "protagonist", "combat_target": roles[1], "wait_frames": 18})
                    act_tags.append("combat")
                elif is_weapon:
                    send_cmd({"cmd": "set_intent", "actor": "protagonist", "intent": "weapon_equip_reload", "task": seq_name, "sub_phase": "draw_weapon", "control_cmd": "GIVE_WEAPON(PISTOL)+RELOAD"})
                    send_cmd({"cmd": "weapon", "actor": "protagonist", "weapon": "WEAPONSPEC_PISTOL_SERVICE_DEFAULT", "rounds": 2, "total": 36})
                    send_cmd({"cmd": "reload", "actor": "protagonist"})
                    act_tags.append("pistol_reload")
                    for ri, r in enumerate(roles[1:], start=1):
                        act = rng.choice(ACTIONS)
                        apply_action(r, act, wait_frames=40 if ri == len(roles) - 1 else 15)
                        act_tags.append(act["name"])
                else:
                    for ri, r in enumerate(roles):
                        act = rng.choice(ACTIONS)
                        send_cmd({"cmd": "set_intent", "actor": r, "intent": act.get("bucket", "hoi_action"), "task": seq_name, "sub_phase": act["name"][:32], "control_cmd": f"PLAY({act['name'][:40]})"})
                        apply_action(r, act, wait_frames=65 if ri == len(roles) - 1 else 20)
                        act_tags.append(act["name"])
                action_label = "+".join(act_tags[:2])[:64]

                # Every 3rd scene: also capture a 16-frame live dynamic burst (Optical Flow + SMPL-X 3D trajectories!)
                if idx % 3 == 0:
                    send_cmd({
                        "cmd": "cam", "mode": "orbit", "center": "group",
                        "azim": rng.choice([55, 80, 115, 250]), "elev": 15.0, "dist": 3.2, "z_off": 0.12, "fov": 48.0,
                        "cam_tag": "exo_dyn_burst", "scene_tag": lm_name, "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "shoot_burst", "seq": seq_name, "prefix": "dyn", "label": action_label,
                        "scene_tag": lm_name, "lighting_tag": lt_name,
                        "num_frames": 16, "stride_frames": 3, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=240.0)

                # Freeze & capture Synchronized Multi-Agent EGO (2 POVs) + Calibrated EXO Rig (8 views) with Exact Masks + Ambient Crowd!
                send_cmd({"cmd": "freeze", "on": True})
                ego_pairs = [("protagonist", roles[1] if len(roles) > 1 else None, "ego01_protagonist")]
                if len(roles) >= 2:
                    ego_pairs.append((roles[1], "protagonist", "ego02_" + roles[1]))
                for ego_act, tgt_act, etag in ego_pairs:
                    send_cmd({
                        "cmd": "cam", "mode": "ego", "actor": ego_act, "lookat_actor": tgt_act,
                        "ego_forward": 0.24, "ego_up": 0.05, "hide_self": True, "fov": 78.0,
                        "cam_tag": etag, "scene_tag": lm_name, "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "shoot", "seq": seq_name, "prefix": etag, "label": action_label,
                        "masks": True, "scene_tag": lm_name, "lighting_tag": lt_name,
                        "include_nearby_radius": 10.0, "max_nearby": 3, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=150.0)

                for v in rig:
                    send_cmd({
                        "cmd": "cam", "mode": "orbit", "center": v.get("center", "group"),
                        "azim": v["azim"], "elev": v["elev"], "dist": v["dist"],
                        "z_off": v.get("z_off", 0.12), "fov": v["fov"], "roll_deg": v.get("roll", 0.0),
                        "cam_tag": v["tag"], "scene_tag": lm_name, "lighting_tag": lt_name,
                    })
                    send_cmd({
                        "cmd": "shoot", "seq": seq_name, "prefix": v["tag"], "label": action_label,
                        "masks": True, "scene_tag": lm_name, "lighting_tag": lt_name,
                        "include_nearby_radius": 10.0, "max_nearby": 3, "raw_root": str(SCRATCH_ROOT),
                    }, timeout_s=150.0)
                send_cmd({"cmd": "freeze", "on": False})

                # Immediately decode directly to 16 TB HDD (.\data\leonida4d_hdd\dataset\<seq>) & purge NVMe scratch!
                raw_seq_dir = SCRATCH_ROOT / seq_name
                s = process_sequence(raw_seq_dir, HDD_DATASET)
                n_added = append_index_rows(HDD_DATASET / seq_name)
                shutil.rmtree(raw_seq_dir, ignore_errors=True)

                total_frames += s["num_frames"]
                scenes_done += 1
                dt_sc = time.time() - t_sc
                print(
                    f"  [SAVED D:] {seq_name}: {s['num_frames']} frames ({dt_sc:.1f}s) | "
                    f"mask_px={s['total_mask_pixels']:,} | depth_err={s.get('median_depth_vs_bone_err_m')}m | "
                    f"reproj_err={s.get('median_reproj_err_px')}px | total={total_frames} frames",
                    flush=True,
                )

                # Refresh Desktop Showcase automatically after first completed continuous scene & every 5 scenes
                if scenes_done in (1, 5, 10, 15, 20, 25, 30):
                    subprocess.run([sys.executable, str(RC_ROOT / "build_desktop_showcase.py")], check=False)

                STATUS_FILE.write_text(json.dumps({
                    "state": "running",
                    "scenes_done": scenes_done,
                    "target_scenes": args.max_scenes,
                    "total_frames": total_frames,
                    "total_hdris": total_hdris,
                    "last_sequence": seq_name,
                    "last_reproj_err_px": s.get("median_reproj_err_px"),
                    "hdd_free_gb": round(free_gb(HDD_ROOT), 1),
                    "elapsed_min": round((time.time() - t_start) / 60.0, 2),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, indent=2), encoding="utf-8")

            except Exception as e:
                print(f"  [WARN] Scene {seq_name} error: {e} (continuing cleanly)", flush=True)
                shutil.rmtree(SCRATCH_ROOT / seq_name, ignore_errors=True)
                time.sleep(2.0)

    finally:
        print("\n=== Tearing down GTA VI Agent Director cleanly ===", flush=True)
        try:
            send_cmd({"cmd": "teardown"}, timeout_s=30.0)
        except Exception:
            pass
        if darner_proc is not None:
            try:
                darner_proc.wait(timeout=45)
            except Exception:
                pass
        STATUS_FILE.write_text(json.dumps({
            "state": "completed",
            "scenes_done": scenes_done,
            "target_scenes": args.max_scenes,
            "total_frames": total_frames,
            "total_hdris": total_hdris,
            "hdd_free_gb": round(free_gb(HDD_ROOT), 1),
            "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2), encoding="utf-8")
        print(f"DONE! Saved {scenes_done} scenes / {total_frames} multi-modal frames / {total_hdris} HDRIs to {HDD_ROOT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
