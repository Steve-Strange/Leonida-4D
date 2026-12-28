#!/usr/bin/env python3
"""
Agent Director CLI / Python SDK for GTA VI Research Data Capture Mode (v2 — CS2-25K-inspired).

Supports:
  - status / clock / weather / freeze / clear_npcs / teardown
  - teleport (with ViceMenu landmark presets + nav.pavement dry-ground snap!)
  - spawn (multi-actor 2..6+ NPCs), object (props + bone attach), bones (direct 3D pose override)
  - action (scenarios, anim clips, combat, face_actor)
  - cam (EXO orbit w/ roll_deg & group framing, explicit 6-DOF, or Multi-Agent First-Person EGO POV!)
  - shoot (multi-modal G-buffer + multi-pass exact masks + optional nearby ambient city crowd capture!)
  - shoot_burst (continuous live temporal capture with dense optical flow & 58-joint 3D trajectories!)
  - shoot_cubemap (6-face 90° linear HDR cubemap -> 360° equirectangular EXR HDRI for Blender/SAPIEN!)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RC_ROOT = Path(r".\capture_runtime")
IPC_DIR = RC_ROOT / "mods" / "scripts" / "research_capture"
RAW_ROOT = RC_ROOT / "raw"
DATASET_ROOT = RC_ROOT / "dataset"

CMD_FILE = IPC_DIR / "agent_cmd.json"
RESP_FILE = IPC_DIR / "agent_resp.json"
AGENT_MODE_FLAG = IPC_DIR / "agent_mode.txt"

# Verified dry Leonida landmarks extracted from ViceMenu.asi
LANDMARKS = {
    "boardwalk_hotel": (1915.8, 574.8, 3.5),
    "surf_mart_beach": (1942.3, 1310.8, 4.8),
    "albany_hotel": (1928.7, 1820.9, 7.5),
    "ajax_gym": (1407.9, 1776.2, 7.4),
    "ayoka_jewelers": (1658.7, 1340.8, 3.2),
    "alpha_tower": (12.2, 2336.5, 3.7),
    "arcadia_towers": (-624.0, 71.5, 3.0),
    "alejas_cafe": (-1228.2, 218.2, 2.6),
    "key_lento_247": (-2005.4, -5353.8, 8.0),
    "aqua_stadium": (597.2, -1856.6, 2.3),
    "ambrosia_raceway": (-2978.9, 4638.7, 25.7),
    "office_524": (1541.0, 1761.6, 5.1),
}


def send_cmd(payload: dict, timeout_s: float = 90.0) -> dict:
    """Send a JSON command to the live GTA VI Lua director and wait for its JSON response."""
    cmd_id = int(time.time() * 1000)
    payload = dict(payload)
    payload["cmd_id"] = cmd_id
    tmp = IPC_DIR / "agent_cmd.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(30):
        try:
            os.replace(tmp, CMD_FILE)
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(0.04)

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if RESP_FILE.exists():
            try:
                resp = json.loads(RESP_FILE.read_text(encoding="utf-8"))
                if int(resp.get("cmd_id", -1)) == cmd_id:
                    return resp
            except Exception:
                pass
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for GTA VI agent response to cmd={payload.get('cmd')} (id={cmd_id})")


def main():
    ap = argparse.ArgumentParser(description="GTA VI Agent Director v2 — Multi-Agent Multi-View Capture SDK")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    sub.add_parser("status", help="Query protagonist pos, heading, spawned NPCs, nearby ped count, and camera")
    sub.add_parser("clear_npcs", help="Delete all spawned NPCs & objects and reset actors")

    p_clk = sub.add_parser("clock", help="Set and optionally pause in-game time of day")
    p_clk.add_argument("--hour", type=int, default=12)
    p_clk.add_argument("--minute", type=int, default=30)
    p_clk.add_argument("--pause", action="store_true", default=True)

    p_w = sub.add_parser("weather", help="Set and freeze weather (EXTRASUNNY, SUNNY, CLOUDS, OVERCAST, RAIN, FOGGY)")
    p_w.add_argument("--type", required=True, dest="weather")

    p_frz = sub.add_parser("freeze", help="Freeze or unfreeze scene time & actors")
    p_frz.add_argument("--on", action="store_true")
    p_frz.add_argument("--off", action="store_true")

    p_cam = sub.add_parser("cam", help="Place camera by orbit, explicit 6-DOF, or multi-agent EGO POV")
    p_cam.add_argument("--mode", choices=["orbit", "ego"], default="orbit")
    p_cam.add_argument("--actor", default="protagonist", help="Actor for EGO mode")
    p_cam.add_argument("--lookat-actor", default=None, help="Target actor to look at in EGO mode")
    p_cam.add_argument("--ego-forward", type=float, default=0.22)
    p_cam.add_argument("--ego-up", type=float, default=0.04)
    p_cam.add_argument("--hide-self", action="store_true")
    p_cam.add_argument("--azim", type=float, default=None)
    p_cam.add_argument("--elev", type=float, default=12.0)
    p_cam.add_argument("--dist", type=float, default=2.6)
    p_cam.add_argument("--z-off", type=float, default=0.1)
    p_cam.add_argument("--roll", type=float, default=0.0, help="Camera roll degrees (Cube 1.5 / E01-04 style)")
    p_cam.add_argument("--pos", type=str, default=None)
    p_cam.add_argument("--lookat", type=str, default=None)
    p_cam.add_argument("--fov", type=float, default=45.0)
    p_cam.add_argument("--center", choices=["protagonist", "duo", "group"], default="protagonist")
    p_cam.add_argument("--tag", default="exo_cam")
    p_cam.add_argument("--no-avoid-walls", action="store_true")

    p_act = sub.add_parser("action", help="Play scenario, anim clip, combat, or face target")
    p_act.add_argument("--actor", default="protagonist")
    p_act.add_argument("--scenario", type=str, default=None)
    p_act.add_argument("--clip", type=str, default=None)
    p_act.add_argument("--combat-target", type=str, default=None)
    p_act.add_argument("--face-actor", type=str, default=None)
    p_act.add_argument("--loop", action="store_true", default=True)
    p_act.add_argument("--wait-frames", type=int, default=45)

    p_tp = sub.add_parser("teleport", help="Teleport protagonist to landmark preset or x,y,z with streaming & dry pavement snap")
    p_tp.add_argument("--landmark", choices=sorted(LANDMARKS.keys()), default=None)
    p_tp.add_argument("--pos", default=None)
    p_tp.add_argument("--x", type=float, default=None)
    p_tp.add_argument("--y", type=float, default=None)
    p_tp.add_argument("--z", type=float, default=None)
    p_tp.add_argument("--heading", type=float, default=None)
    p_tp.add_argument("--pavement", action="store_true", default=True)
    p_tp.add_argument("--no-pavement", action="store_true")
    p_tp.add_argument("--no-ground-snap", action="store_true")

    p_sp = sub.add_parser("spawn", help="Spawn an NPC relative to protagonist")
    p_sp.add_argument("--role", default="npc_partner")
    p_sp.add_argument("--pattern", default="a_f_y_beach")
    p_sp.add_argument("--offset", default="0,1.3,0")
    p_sp.add_argument("--heading-offset", type=float, default=None)
    p_sp.add_argument("--no-face-player", action="store_true")

    p_sh = sub.add_parser("shoot", help="Capture synchronized multi-modal frame (+ optional masks & nearby crowd)")
    p_sh.add_argument("--seq", required=True)
    p_sh.add_argument("--prefix", required=True)
    p_sh.add_argument("--label", default="agent_shot")
    p_sh.add_argument("--scene-tag", default="")
    p_sh.add_argument("--lighting-tag", default="")
    p_sh.add_argument("--masks", action="store_true")
    p_sh.add_argument("--nearby-radius", type=float, default=0.0)
    p_sh.add_argument("--max-nearby", type=int, default=4)
    p_sh.add_argument("--process", action="store_true")

    p_bu = sub.add_parser("shoot_burst", help="Capture continuous live dynamic burst (Optical Flow + 58-joint 3D trajectories)")
    p_bu.add_argument("--seq", required=True)
    p_bu.add_argument("--prefix", default="b")
    p_bu.add_argument("--label", default="dynamic_burst")
    p_bu.add_argument("--scene-tag", default="")
    p_bu.add_argument("--lighting-tag", default="")
    p_bu.add_argument("--num-frames", type=int, default=12)
    p_bu.add_argument("--stride", type=int, default=4)

    p_cm = sub.add_parser("shoot_cubemap", help="Capture 6-face 90-deg linear HDR cubemap for 360-deg EXR HDRI")
    p_cm.add_argument("--name", required=True)
    p_cm.add_argument("--height", type=float, default=1.45)

    sub.add_parser("teardown", help="Restore gameplay camera, HUD, unfreeze, and delete spawned NPCs")

    args = ap.parse_args()

    if args.subcmd == "status":
        print(json.dumps(send_cmd({"cmd": "status"}), indent=2))
    elif args.subcmd == "clear_npcs":
        print(json.dumps(send_cmd({"cmd": "clear_npcs"}), indent=2))
    elif args.subcmd == "clock":
        print(json.dumps(send_cmd({"cmd": "clock", "hour": args.hour, "minute": args.minute, "pause": args.pause}), indent=2))
    elif args.subcmd == "weather":
        print(json.dumps(send_cmd({"cmd": "weather", "weather": args.weather, "freeze": True}), indent=2))
    elif args.subcmd == "freeze":
        on = True if args.on else (False if args.off else True)
        print(json.dumps(send_cmd({"cmd": "freeze", "on": on}), indent=2))
    elif args.subcmd == "cam":
        payload = {
            "cmd": "cam", "mode": args.mode, "fov": args.fov,
            "roll_deg": args.roll, "center": args.center, "cam_tag": args.tag,
            "avoid_walls": not args.no_avoid_walls,
        }
        if args.mode == "ego":
            payload.update({
                "actor": args.actor, "lookat_actor": args.lookat_actor,
                "ego_forward": args.ego_forward, "ego_up": args.ego_up,
                "hide_self": args.hide_self, "z_off": args.z_off,
            })
        elif args.pos and args.lookat:
            payload["pos"] = [float(v) for v in args.pos.split(",")]
            payload["lookat"] = [float(v) for v in args.lookat.split(",")]
        else:
            payload["azim"] = 0.0 if args.azim is None else args.azim
            payload["elev"] = args.elev
            payload["dist"] = args.dist
            payload["z_off"] = args.z_off
        print(json.dumps(send_cmd(payload), indent=2))
    elif args.subcmd == "action":
        payload = {"cmd": "action", "actor": args.actor, "loop": args.loop, "wait_frames": args.wait_frames}
        if args.scenario:
            payload["scenario"] = int(args.scenario, 0)
        if args.clip:
            d, c = args.clip.split(":", 1)
            payload["dict"] = d
            payload["clip"] = c
        if args.combat_target:
            payload["combat_target"] = args.combat_target
        if args.face_actor:
            payload["face_actor"] = args.face_actor
        print(json.dumps(send_cmd(payload), indent=2))
    elif args.subcmd == "teleport":
        if args.landmark:
            coords = list(LANDMARKS[args.landmark])
        elif args.pos is not None:
            coords = [float(v) for v in args.pos.split(",")]
        elif args.x is not None and args.y is not None and args.z is not None:
            coords = [args.x, args.y, args.z]
        else:
            raise SystemExit("Provide --landmark, --pos=x,y,z, or --x --y --z")
        payload = {
            "cmd": "teleport",
            "pos": coords,
            "use_pavement": (not args.no_pavement),
            "ground_snap": (not args.no_ground_snap),
        }
        if args.heading is not None:
            payload["heading_deg"] = args.heading
        print(json.dumps(send_cmd(payload, timeout_s=120.0), indent=2))
    elif args.subcmd == "spawn":
        ox, oy, oz = [float(v) for v in args.offset.split(",")]
        payload = {
            "cmd": "spawn", "role": args.role, "pattern": args.pattern,
            "offset": [ox, oy, oz], "face_player": not args.no_face_player,
        }
        if args.heading_offset is not None:
            payload["heading_offset_deg"] = args.heading_offset
        print(json.dumps(send_cmd(payload), indent=2))
    elif args.subcmd == "shoot":
        resp = send_cmd({
            "cmd": "shoot", "seq": args.seq, "prefix": args.prefix,
            "label": args.label, "masks": args.masks,
            "scene_tag": args.scene_tag, "lighting_tag": args.lighting_tag,
            "include_nearby_radius": args.nearby_radius, "max_nearby": args.max_nearby,
        }, timeout_s=120.0)
        print(json.dumps(resp, indent=2))
        if args.process and resp.get("ok"):
            subprocess.run([sys.executable, str(RC_ROOT / "process_dataset.py")], check=True)
    elif args.subcmd == "shoot_burst":
        resp = send_cmd({
            "cmd": "shoot_burst", "seq": args.seq, "prefix": args.prefix,
            "label": args.label, "scene_tag": args.scene_tag, "lighting_tag": args.lighting_tag,
            "num_frames": args.num_frames, "stride_frames": args.stride,
        }, timeout_s=180.0)
        print(json.dumps(resp, indent=2))
    elif args.subcmd == "shoot_cubemap":
        resp = send_cmd({
            "cmd": "shoot_cubemap", "name": args.name, "height": args.height,
        }, timeout_s=120.0)
        print(json.dumps(resp, indent=2))
    elif args.subcmd == "teardown":
        print(json.dumps(send_cmd({"cmd": "teardown"}), indent=2))


if __name__ == "__main__":
    main()
