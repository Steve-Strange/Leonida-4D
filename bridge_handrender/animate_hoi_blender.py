#!/usr/bin/env python3
"""
Blender 4.5+ Dynamic 4D HOI Animator for Leonida-4D Object Asset Library + 58-Joint / SMPL-X Rigs.

Loads:
  - A synchronized 6-DoF HOI rig (.npz) exported by `extraction/export_hoi_object_assets.py`
  - Canonical 3D object meshes (.obj / .ply) from `object_asset_library/meshes/`
    OR user-supplied open-source YCB / Objaverse / SAPIEN CAD meshes (`--swap-mesh model_key=path.obj`)
  - Optional 360-degree linear float32 HDRI (.hdr) for photorealistic relighting

Keyframes every frame so BOTH the articulated human/hands and grasped 3D objects move together
in exact metric world coordinates (or attached via T_wrist(t) @ T_rel_hand_to_obj for custom SMPL-X avatars!).

Usage:
  blender --background --python bridge_handrender/animate_hoi_blender.py -- \
    --rig ./data/object_asset_library/hoi_rigs/ep03_phone_grasp_selfie_duo_hoi_rig.npz \
    --asset-dir ./data/object_asset_library \
    --hdri ./data/leonida4d/hdris/leonida_beach_midday.hdr \
    --out-blend ./out_hoi_scene.blend
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", type=Path, required=True)
    ap.add_argument("--asset-dir", type=Path, required=True)
    ap.add_argument("--hdri", type=Path, default=None)
    ap.add_argument("--swap-mesh", action="append", default=[], help="Override model_key=path/to/open_cad.obj")
    ap.add_argument("--out-blend", type=Path, default=Path("./leonida4d_hoi_animated.blend"))
    ap.add_argument("--fps", type=int, default=15)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    import bpy
    from mathutils import Matrix

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = args.fps

    data = np.load(args.rig, allow_pickle=False)
    joints = data["human_joints_58"]     # (T, B, 3)
    obj_world_T = data["obj_world_T"]    # (T, M, 4, 4)
    obj_keys = [str(x) for x in data["object_keys"]]
    bone_names = [str(x) for x in data["bone_names"]]
    T, B, _ = joints.shape
    scene.frame_start = 1
    scene.frame_end = T

    # Optional 360-degree linear HDRI world lighting
    if args.hdri and args.hdri.exists():
        world = bpy.data.worlds.new("LeonidaHDRI")
        scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        n_env = nt.nodes.new("ShaderNodeTexEnvironment")
        n_env.image = bpy.data.images.load(str(args.hdri))
        n_bg = nt.nodes.new("ShaderNodeBackground")
        n_out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(n_env.outputs["Color"], n_bg.inputs["Color"])
        nt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])

    # Center scene around frame-0 pelvis so Blender viewport is at origin
    origin = np.nanmedian(joints[0], axis=0)
    if not np.all(np.isfinite(origin)):
        origin = np.zeros(3)

    # 1. Create animated 58-joint articulated human markers (ready to drive SMPL-X / MANO IK constraints)
    col_human = bpy.data.collections.new("Human_58Joints")
    scene.collection.children.link(col_human)
    joint_objs = []
    for bi in range(min(B, len(bone_names))):
        bname = bone_names[bi]
        r = 0.008 if "Finger" in bname else (0.018 if "Hand" in bname else 0.025)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=10, ring_count=6)
        ob = bpy.context.active_object
        ob.name = f"Joint_{bname}"
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        col_human.objects.link(ob)
        joint_objs.append((bi, ob))

    for ti in range(T):
        frame = ti + 1
        for bi, ob in joint_objs:
            p = joints[ti, bi]
            if np.all(np.isfinite(p)):
                ob.location = tuple((p - origin).tolist())
                ob.keyframe_insert(data_path="location", frame=frame)

    # 2. Load & keyframe every tracked 3D object asset (canonical mesh or swapped open-source CAD)
    swaps = dict(item.split("=", 1) for item in args.swap_mesh if "=" in item)
    col_objs = bpy.data.collections.new("HOI_Objects_6DoF")
    scene.collection.children.link(col_objs)

    for mi, mk in enumerate(obj_keys):
        if mk in swaps:
            mesh_path = Path(swaps[mk])
        else:
            obj_cand = args.asset_dir / "meshes" / f"obj_{mk}_hull.obj"
            ply_cand = args.asset_dir / "meshes" / f"obj_{mk}_canonical.ply"
            mesh_path = obj_cand if obj_cand.exists() else ply_cand
        if mesh_path.exists() and mesh_path.suffix.lower() == ".obj":
            bpy.ops.wm.obj_import(filepath=str(mesh_path))
            ob = bpy.context.selected_objects[0]
        elif mesh_path.exists() and mesh_path.suffix.lower() == ".ply":
            bpy.ops.wm.ply_import(filepath=str(mesh_path))
            ob = bpy.context.selected_objects[0]
        else:
            bpy.ops.mesh.primitive_cube_add(size=0.14)
            ob = bpy.context.active_object
        ob.name = f"HOI_Obj_{mk}"
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        col_objs.objects.link(ob)

        for ti in range(T):
            mat = obj_world_T[ti, mi].copy()
            if np.all(np.isfinite(mat)):
                mat[:3, 3] -= origin
                ob.matrix_world = Matrix(mat.tolist())
                ob.keyframe_insert(data_path="location", frame=ti + 1)
                ob.keyframe_insert(data_path="rotation_euler", frame=ti + 1)

    args.out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend))
    print(f"[BLENDER HOI RIG SAVED] {args.out_blend} ({T} frames, {len(joint_objs)} joints, {len(obj_keys)} 6-DoF objects)")


if __name__ == "__main__":
    main()
