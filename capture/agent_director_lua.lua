-- GTA VI Automated Research Multi-View Human & Interaction Capture Orchestrator
-- Runs inside ViceHook v0.36.0 (ViceLua.asi) in Darner, synchronized with ResearchGBuffer.dll.
-- Records:
--   1. Protagonist Solo Multi-View 360° Frozen Dome (8 viewpoints + pixel-exact instance mask via depth diff)
--   2. Protagonist Diverse Solo Actions (Selfie/Phone close-up for hand/finger mocap, Squat/Kneel, Arms-Crossed)
--   3. Protagonist Dynamic Motion Sequence (10 sequential frames w/ live optical flow & 3D/2D skeleton trajectories)
--   4. Protagonist + NPC Two-Person Interaction 360° Multi-View Dome (6 viewpoints + per-person instance masks!)
--   5. Protagonist + NPC Close Interaction (upper-body/hands interaction, 3 viewpoints + per-person instance masks!)
--   6. Protagonist + NPC Dynamic Motion Interaction (10 sequential frames w/ live optical flow & 2-person skeletons!)

local RAW_ROOT = "E:\\Games\\GTA6-VIctory\\ResearchCapture\\raw"
local ok_nav, nav = pcall(require, "nav")
if not ok_nav then nav = nil end

-- RAGE 9 Bone Tag formula verified from ViceHook SDK (sdk/inc/main.h):
-- boneTag = (ElfHash(UPPER_NAME) % 0xFE8F) + 0x170
local function elf_hash(s)
  s = string.upper(s)
  local h = 0
  for i = 1, #s do
    h = ((h << 4) + string.byte(s, i)) & 0xFFFFFFFF
    local g = h & 0xF0000000
    if g ~= 0 then
      h = h ~ (g >> 24)
    end
    h = h & ((~g) & 0xFFFFFFFF)
  end
  return h
end

local function bone_tag(name)
  return (elf_hash(name) % 0xFE8F) + 0x170
end

-- Full-body + 5-finger bilateral hand skeleton catalog
local CANDIDATE_BONES = {
  "SKEL_ROOT", "SKEL_PELVIS", "SKEL_SPINE_ROOT",
  "SKEL_SPINE0", "SKEL_SPINE1", "SKEL_SPINE2", "SKEL_SPINE3", "SKEL_SPINE4", "SKEL_SPINE5",
  "SKEL_NECK0", "SKEL_NECK1", "SKEL_NECK2", "SKEL_HEAD",
  "SKEL_L_CLAVICLE", "SKEL_L_UPPERARM", "SKEL_L_FOREARM", "SKEL_L_HAND",
  "SKEL_R_CLAVICLE", "SKEL_R_UPPERARM", "SKEL_R_FOREARM", "SKEL_R_HAND",
  "SKEL_L_THIGH", "SKEL_L_CALF", "SKEL_L_FOOT", "SKEL_L_TOE0",
  "SKEL_R_THIGH", "SKEL_R_CALF", "SKEL_R_FOOT", "SKEL_R_TOE0",
  -- Left hand fingers (thumb 0, index 1, middle 2, ring 3, pinky 4)
  "SKEL_L_FINGER00", "SKEL_L_FINGER01", "SKEL_L_FINGER02",
  "SKEL_L_FINGER10", "SKEL_L_FINGER11", "SKEL_L_FINGER12",
  "SKEL_L_FINGER20", "SKEL_L_FINGER21", "SKEL_L_FINGER22",
  "SKEL_L_FINGER30", "SKEL_L_FINGER31", "SKEL_L_FINGER32",
  "SKEL_L_FINGER40", "SKEL_L_FINGER41", "SKEL_L_FINGER42",
  -- Right hand fingers
  "SKEL_R_FINGER00", "SKEL_R_FINGER01", "SKEL_R_FINGER02",
  "SKEL_R_FINGER10", "SKEL_R_FINGER11", "SKEL_R_FINGER12",
  "SKEL_R_FINGER20", "SKEL_R_FINGER21", "SKEL_R_FINGER22",
  "SKEL_R_FINGER30", "SKEL_R_FINGER31", "SKEL_R_FINGER32",
  "SKEL_R_FINGER40", "SKEL_R_FINGER41", "SKEL_R_FINGER42",
}

local BONE_TAGS = {}
for _, bname in ipairs(CANDIDATE_BONES) do
  BONE_TAGS[bname] = bone_tag(bname)
end

local function log(msg)
  vh.log("[ResearchCapture] " .. tostring(msg))
  pcall(vh.log_file, tostring(msg))
end

local function safe_native(name, ...)
  local ok, res = pcall(vh.native, name, ...)
  if ok then return res end
  return nil
end

local function wait_frames(n)
  for _ = 1, n do vh.wait(0) end
end

local function set_hud_hidden(on)
  hide_hud_active = on
end

vh.on_frame(function()
  -- Script cameras + NGX Output buffer are already HUD-less
end)

-- Sync IPC with ResearchGBuffer.dll
local seq_counter = 0

local function wait_gbuffer_ready(max_frames)
  for _ = 1, max_frames do
    local txt = vh.read_file("gbuffer_ready.txt")
    if txt and txt:find("ready") then return true end
    vh.wait(0)
  end
  return false
end

local function trigger_and_wait_capture(mode, out_dir, prefix, meta_tbl)
  seq_counter = seq_counter + 1
  local sid = seq_counter
  if meta_tbl then
    meta_tbl.seq_id = sid
    meta_tbl.capture_mode = mode
    vh.write_file("meta_latest.json", vh.json.encode(meta_tbl))
  end
  vh.write_file("capture_req.txt", string.format("%d|%s|%s|%s\n", sid, mode, out_dir, prefix))
  local expect = tostring(sid) .. "|"
  for _ = 1, 240 do
    vh.wait(0)
    local ack = vh.read_file("capture_ack.txt")
    if ack and ack:sub(1, #expect) == expect then
      return true, ack
    end
  end
  log("WARN timeout waiting for capture_ack seq=" .. tostring(sid) .. " prefix=" .. prefix)
  return false, "timeout"
end

-- Extract full 3D + 2D + raycast-visibility skeleton for a ped
local function extract_ped_info(ped, role, cam_pos)
  if not ped or not safe_native("ENTITY::DOES_ENTITY_EXIST", ped) then return nil end
  local pos = safe_native("ENTITY::GET_ENTITY_COORDS", ped, true)
  if not pos then return nil end
  local heading = safe_native("ENTITY::GET_ENTITY_HEADING", ped) or 0.0
  local speed = safe_native("ENTITY::GET_ENTITY_SPEED", ped) or 0.0
  local erot = safe_native("ENTITY::GET_ENTITY_ROTATION", ped, 2) or {x = 0, y = 0, z = 0}
  local mkey = vh.model_key(ped)
  local mname = mkey and vh.model_name(mkey) or "unknown"

  local bones = {}
  local valid_count = 0
  local min_u, min_v, max_u, max_v = 1.0, 1.0, 0.0, 0.0
  local any_on_screen = false

  for _, bname in ipairs(CANDIDATE_BONES) do
    local tag = BONE_TAGS[bname]
    local idx = safe_native("PED::GET_PED_BONE_INDEX", ped, tag)
    if idx and idx >= 0 then
      local wpos = safe_native("PED::GET_PED_BONE_COORDS", ped, tag, {x = 0.0, y = 0.0, z = 0.0})
      if not wpos or (wpos.x == 0 and wpos.y == 0 and wpos.z == 0) then
        wpos = safe_native("ENTITY::GET_WORLD_POSITION_OF_ENTITY_BONE", ped, idx)
      end
      if wpos then
        valid_count = valid_count + 1
        local su, sv = vh.world_to_screen(wpos)
        local on_screen = (su ~= nil and sv ~= nil and su >= 0.0 and su <= 1.0 and sv >= 0.0 and sv <= 1.0)
        if on_screen then
          any_on_screen = true
          if su < min_u then min_u = su end
          if sv < min_v then min_v = sv end
          if su > max_u then max_u = su end
          if sv > max_v then max_v = sv end
        end

        -- 3D raycast from camera to bone for occlusion check
        local vis = false
        if on_screen and cam_pos then
          local hit = vh.raycast(cam_pos, wpos, {ignore = false, options = 7, flags = -1})
          if not hit then
            vis = true
          elseif hit.entity and hit.entity == ped then
            vis = true
          else
            local dx = hit.pos.x - wpos.x
            local dy = hit.pos.y - wpos.y
            local dz = hit.pos.z - wpos.z
            if (dx * dx + dy * dy + dz * dz) < 0.09 then
              vis = true
            end
          end
        end

        local lpos = safe_native("ENTITY::VI_GET_LOCAL_POSITION_OF_ENTITY_BONE", ped, idx)
        local lrot = safe_native("ENTITY::VI_GET_LOCAL_ROTATION_OF_ENTITY_BONE", ped, idx, false, 2)

        bones[bname] = {
          tag = tag,
          index = idx,
          world = {wpos.x, wpos.y, wpos.z},
          screen = (su and sv) and {su, sv} or nil,
          on_screen = on_screen,
          visible = vis,
          local_pos = lpos and {lpos.x, lpos.y, lpos.z} or nil,
          local_rot = lrot and {lrot.x, lrot.y, lrot.z} or nil,
        }
      end
    end
  end

  local bbox2d = nil
  if any_on_screen then
    bbox2d = {min_u, min_v, max_u, max_v}
  end

  local worn_cnt = 0
  local ok_w, worn = pcall(vh.ped_worn, ped)
  if ok_w and type(worn) == "table" then worn_cnt = #worn end

  return {
    role = role,
    handle = tostring(ped),
    model_key = mkey and string.format("0x%X", mkey) or "0x0",
    model_name = mname,
    worn_count = worn_cnt,
    world_pos = {pos.x, pos.y, pos.z},
    heading_rad = heading,
    speed_mps = speed,
    entity_rot = {erot.x, erot.y, erot.z},
    bone_count = valid_count,
    bbox_2d_norm = bbox2d,
    bones = bones,
  }
end

local actor_intents = {}

local function get_entity_obb(obj, mkey, mname)
  -- Primary (verified RAGE 9 native): entity-direct tight bounding box
  local ok_b1, bmin = pcall(vh.buffer, 32)
  local ok_b2, bmax = pcall(vh.buffer, 32)
  if ok_b1 and ok_b2 and bmin and bmax then
    local ok_e = pcall(vh.native, "ENTITY::VI_GET_ENTITY_BOUNDING_BOX", obj, bmin, bmax)
    if ok_e then
      local ok_v1, v1 = pcall(function() return bmin:vector(0) end)
      local ok_v2, v2 = pcall(function() return bmax:vector(0) end)
      if ok_v1 and ok_v2 and v1 and v2 then
        local dx = math.abs(v2.x - v1.x)
        local dy = math.abs(v2.y - v1.y)
        local dz = math.abs(v2.z - v1.z)
        if (dx > 0.005 or dy > 0.005 or dz > 0.005) and dx < 20.0 and dy < 20.0 and dz < 20.0 then
          return {v1.x, v1.y, v1.z}, {v2.x, v2.y, v2.z}, "vi_entity_bbox"
        end
      end
    end
    -- Fallback: proper 32-bit model hash from GET_ENTITY_MODEL or JOAAT(model_name)
    local h32 = safe_native("ENTITY::GET_ENTITY_MODEL", obj)
    if (not h32 or h32 == 0) and mname and type(mname) == "string" and mname:sub(1, 4) ~= "obj_" then
      h32 = vh.joaat(mname)
    end
    if h32 and h32 ~= 0 then
      local ok_d = pcall(vh.native, "MISC::GET_MODEL_DIMENSIONS", h32, bmin, bmax)
      if ok_d then
        local ok_v1, v1 = pcall(function() return bmin:vector(0) end)
        local ok_v2, v2 = pcall(function() return bmax:vector(0) end)
        if ok_v1 and ok_v2 and v1 and v2 then
          local dx = math.abs(v2.x - v1.x)
          local dy = math.abs(v2.y - v1.y)
          local dz = math.abs(v2.z - v1.z)
          if (dx > 0.005 or dy > 0.005 or dz > 0.005) and dx < 20.0 and dy < 20.0 and dz < 20.0 then
            return {v1.x, v1.y, v1.z}, {v2.x, v2.y, v2.z}, "model_dimensions"
          end
        end
      end
    end
  end
  return nil, nil, nil
end

local HAND_BONE_KEYS_L = {
  "SKEL_L_HAND", "SKEL_L_FINGER00", "SKEL_L_FINGER01", "SKEL_L_FINGER02",
  "SKEL_L_FINGER10", "SKEL_L_FINGER11", "SKEL_L_FINGER12",
  "SKEL_L_FINGER20", "SKEL_L_FINGER21", "SKEL_L_FINGER22",
  "SKEL_L_FINGER30", "SKEL_L_FINGER31", "SKEL_L_FINGER32",
  "SKEL_L_FINGER40", "SKEL_L_FINGER41", "SKEL_L_FINGER42",
}
local HAND_BONE_KEYS_R = {
  "SKEL_R_HAND", "SKEL_R_FINGER00", "SKEL_R_FINGER01", "SKEL_R_FINGER02",
  "SKEL_R_FINGER10", "SKEL_R_FINGER11", "SKEL_R_FINGER12",
  "SKEL_R_FINGER20", "SKEL_R_FINGER21", "SKEL_R_FINGER22",
  "SKEL_R_FINGER30", "SKEL_R_FINGER31", "SKEL_R_FINGER32",
  "SKEL_R_FINGER40", "SKEL_R_FINGER41", "SKEL_R_FINGER42",
}

local function min_hand_bones_dist(pos, bones, key_list)
  if not bones then return nil, nil end
  local best_d, best_k = nil, nil
  for _, k in ipairs(key_list) do
    local b = bones[k]
    local w = b and b.world
    if w then
      local d = math.sqrt((pos.x - w[1])^2 + (pos.y - w[2])^2 + (pos.z - w[3])^2)
      if not best_d or d < best_d then
        best_d = d
        best_k = k
      end
    end
  end
  return best_d, best_k
end

local function extract_object_info(obj, obj_id, owner_actor_id, actors_info)
  if not obj or not safe_native("ENTITY::DOES_ENTITY_EXIST", obj) then return nil end
  local pos = safe_native("ENTITY::GET_ENTITY_COORDS", obj, true)
  if not pos then return nil end
  local erot = safe_native("ENTITY::GET_ENTITY_ROTATION", obj, 2) or {x = 0, y = 0, z = 0}
  local fwd = safe_native("ENTITY::GET_ENTITY_FORWARD_VECTOR", obj) or {x = 0, y = 1, z = 0}
  local spd = safe_native("ENTITY::GET_ENTITY_SPEED", obj) or 0.0
  local mkey = vh.model_key(obj)
  local mname = (mkey and vh.model_name(mkey)) or string.format("obj_0x%X", mkey or 0)
  local obb_min, obb_max, obb_src = get_entity_obb(obj, mkey, mname)

  -- Exact orthonormal 3x3 world basis via entity-local unit axis offsets (Euler-ambiguity-free!)
  local right_vec, up_vec = nil, nil
  local px = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", obj, {x = 1.0, y = 0.0, z = 0.0})
  local pz = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", obj, {x = 0.0, y = 0.0, z = 1.0})
  if px and pz then
    right_vec = {px.x - pos.x, px.y - pos.y, px.z - pos.z}
    up_vec = {pz.x - pos.x, pz.y - pos.y, pz.z - pos.z}
  end

  -- Auto-resolve owning actor via GET_ENTITY_ATTACHED_TO (fixes Lua 0-is-truthy bug!)
  local resolved_owner = (owner_actor_id and owner_actor_id > 0) and owner_actor_id or 0
  local att = safe_native("ENTITY::GET_ENTITY_ATTACHED_TO", obj)
  if att and att ~= 0 then
    local att_s = tostring(att)
    for _, a in ipairs(actors_info or {}) do
      if a.handle == att_s then
        resolved_owner = a.instance_id
        break
      end
    end
  end

  -- Compute exact 16-bone hand+finger proximity against owning actor, else closest actor!
  local dist_l, dist_r, finger_l, finger_r = nil, nil, nil, nil
  local closest_actor_id = resolved_owner
  local best_any = 1e9
  for _, a in ipairs(actors_info or {}) do
    if resolved_owner == 0 or a.instance_id == resolved_owner then
      local dl, fl = min_hand_bones_dist(pos, a.bones, HAND_BONE_KEYS_L)
      local dr, fr = min_hand_bones_dist(pos, a.bones, HAND_BONE_KEYS_R)
      local m = math.min(dl or 1e9, dr or 1e9)
      if m < best_any then
        best_any = m
        dist_l, finger_l = dl, fl
        dist_r, finger_r = dr, fr
        closest_actor_id = a.instance_id
      end
    end
  end
  if resolved_owner == 0 and best_any < 0.28 then
    resolved_owner = closest_actor_id
  end

  return {
    object_id = obj_id,
    handle = tostring(obj),
    owner_actor_id = resolved_owner,
    attached_entity = (att and att ~= 0) and tostring(att) or nil,
    model_key = mkey and string.format("0x%X", mkey) or "0x0",
    model_name = mname,
    world_pos = {pos.x, pos.y, pos.z},
    rot_rad = {erot.x, erot.y, erot.z},
    right_vec = right_vec,
    forward_vec = {fwd.x, fwd.y, fwd.z},
    up_vec = up_vec,
    speed_mps = spd,
    obb_min_local = obb_min,
    obb_max_local = obb_max,
    obb_source = obb_src,
    dist_to_L_hand_m = dist_l and (math.floor(dist_l * 10000) / 10000) or nil,
    dist_to_R_hand_m = dist_r and (math.floor(dist_r * 10000) / 10000) or nil,
    closest_finger_L = finger_l,
    closest_finger_R = finger_r,
    hand_contact_L = (dist_l ~= nil and dist_l < 0.16),
    hand_contact_R = (dist_r ~= nil and dist_r < 0.16),
  }
end

local function extract_actor_state(ped, role)
  local it = actor_intents[role] or {}
  local is_rel = safe_native("PED::IS_PED_RELOADING", ped) == true
  local is_sht = safe_native("PED::IS_PED_SHOOTING", ped) == true
  local is_mel = safe_native("PED::IS_PED_IN_MELEE_COMBAT", ped) == true
  local is_scn = safe_native("PED::IS_PED_USING_ANY_SCENARIO", ped, false) == true
  local is_aim = (role == "protagonist") and (safe_native("PLAYER::IS_PLAYER_FREE_AIMING", 0) == true) or false
  local w_ent = safe_native("WEAPON::GET_CURRENT_PED_WEAPON_ENTITY_INDEX", ped, 0)
  local rounds, total, mag_sz, whash = nil, nil, nil, nil
  local ok_a, alist = pcall(vh.ped_ammo, ped)
  if ok_a and alist and #alist > 0 then
    whash = string.format("0x%X", alist[1].weapon or 0)
    rounds = alist[1].rounds
    total = alist[1].total
    mag_sz = alist[1].magazine_size
  end
  return {
    intent = it.intent or "",
    task = it.task or "",
    sub_phase = it.sub_phase or "",
    control_cmd = it.control_cmd or "",
    is_reloading = is_rel,
    is_shooting = is_sht,
    is_melee = is_mel,
    is_aiming = is_aim,
    is_using_scenario = is_scn,
    weapon_entity = (w_ent and w_ent ~= 0) and tostring(w_ent) or nil,
    weapon_hash = whash,
    ammo_rounds = rounds,
    ammo_total = total,
    ammo_mag_size = mag_sz,
  }, w_ent
end

local hide_protag = false

local function build_frame_meta(seq_name, action_label, cam_cfg, actor_list)
  local cam_pos = safe_native("CAM::GET_FINAL_RENDERED_CAM_COORD") or cam_cfg.pos
  local cam_rot = safe_native("CAM::GET_FINAL_RENDERED_CAM_ROT", 2) or {x = 0, y = 0, z = 0}
  local cam_fov = safe_native("CAM::GET_FINAL_RENDERED_CAM_FOV") or cam_cfg.fov or 50.0
  local cam_near = safe_native("CAM::GET_FINAL_RENDERED_CAM_NEAR_CLIP") or 0.15
  local cam_far = safe_native("CAM::GET_FINAL_RENDERED_CAM_FAR_CLIP") or 10000.0

  local actors = {}
  local seen = {}
  local held_weapons = {}
  for _, entry in ipairs(actor_list) do
    local info = extract_ped_info(entry.ped, entry.role, cam_pos)
    if info then
      info.instance_id = entry.instance_id
      local st, w_ent = extract_actor_state(entry.ped, entry.role)
      info.state = st
      actors[#actors + 1] = info
      seen[tostring(entry.ped)] = true
      if w_ent and w_ent ~= 0 and safe_native("ENTITY::DOES_ENTITY_EXIST", w_ent) then
        held_weapons[#held_weapons + 1] = {ent = w_ent, owner_id = entry.instance_id}
      end
    end
  end

  -- Also record any nearby ambient NPCs within 10 m (never pick up hidden protagonist!)
  local me_ped = safe_native("PLAYER::PLAYER_PED_ID")
  if hide_protag and me_ped then seen[tostring(me_ped)] = true end
  local center = cam_cfg.target or cam_pos
  local nearby = vh.nearby("ped", center, 10.0) or {}
  local amb_idx = 0
  for _, p in ipairs(nearby) do
    if not seen[tostring(p)] then
      amb_idx = amb_idx + 1
      if amb_idx <= 4 then
        local info = extract_ped_info(p, "ambient_" .. amb_idx, cam_pos)
        if info then
          info.instance_id = 100 + amb_idx
          actors[#actors + 1] = info
        end
      end
    end
  end

  -- Collect ALL interacted objects: held weapons + spawned props + nearby objects within 3.5m
  local objects = {}
  local seen_obj = {}
  local oid = 0
  for _, hw in ipairs(held_weapons) do
    if not seen_obj[tostring(hw.ent)] then
      seen_obj[tostring(hw.ent)] = true
      oid = oid + 1
      local oi = extract_object_info(hw.ent, oid, hw.owner_id, actors)
      if oi then objects[#objects + 1] = oi end
    end
  end
  for _, so in ipairs(spawned_objects or {}) do
    if not seen_obj[tostring(so)] then
      seen_obj[tostring(so)] = true
      oid = oid + 1
      local oi = extract_object_info(so, oid, 0, actors)
      if oi then objects[#objects + 1] = oi end
    end
  end
  local near_objs = vh.nearby("object", center, 3.5) or {}
  local n_near_o = 0
  for _, no in ipairs(near_objs) do
    if not seen_obj[tostring(no)] then
      seen_obj[tostring(no)] = true
      n_near_o = n_near_o + 1
      if n_near_o <= 4 then
        oid = oid + 1
        local oi = extract_object_info(no, oid, 0, actors)
        if oi then objects[#objects + 1] = oi end
      end
    end
  end

  local cam_meta = {
      pos = {cam_pos.x, cam_pos.y, cam_pos.z},
      rot_rad = {cam_rot.x, cam_rot.y, cam_rot.z},
      fov_deg = cam_fov,
      near_clip = cam_near,
      far_clip = cam_far,
      cam_type = cam_cfg.cam_type or "exo",
      cam_tag = cam_cfg.cam_tag or "exo_cam",
      roll_deg = cam_cfg.roll_deg or 0.0,
      orbit = {
        azim_deg = cam_cfg.azim_deg or 0,
        elev_deg = cam_cfg.elev_deg or 0,
        dist_m = cam_cfg.dist_m or 0,
        target = {center.x, center.y, center.z},
      },
  }
  return {
    sequence = seq_name,
    action = action_label,
    scene_tag = cam_cfg.scene_tag or "",
    lighting_tag = cam_cfg.lighting_tag or "",
    ticks_ms = vh.ticks(),
    camera = cam_meta,
    actors = actors,
    objects = objects,
  }
end

-- Script Camera Rig helper
local active_cam = nil

local function create_rig_cam(pos, target, fov)
  if active_cam then
    safe_native("CAM::RENDER_SCRIPT_CAMS", false, false, 0, true, false, 0)
    safe_native("CAM::DESTROY_CAM", active_cam, false)
    active_cam = nil
  end
  local cam = safe_native("CAM::CREATE_CAMERA_WITH_PARAMS", vh.joaat("DEFAULT_SCRIPTED_CAMERA"), pos, {x = 0, y = 0, z = 0}, fov, true, 2)
  if not cam or cam == 0 then
    cam = safe_native("CAM::CREATE_CAMERA", vh.joaat("DEFAULT_SCRIPTED_CAMERA"), true)
    if cam and cam ~= 0 then
      safe_native("CAM::SET_CAM_COORD", cam, pos, false)
      safe_native("CAM::SET_CAM_FOV", cam, fov)
    end
  end
  if cam and cam ~= 0 then
    safe_native("CAM::POINT_CAM_AT_COORD", cam, target)
    safe_native("CAM::SET_CAM_ACTIVE", cam, true)
    safe_native("CAM::RENDER_SCRIPT_CAMS", true, false, 0, true, false, 0)
    active_cam = cam
  end
  return cam
end

local function move_rig_cam(pos, target, fov, roll_deg)
  if (not active_cam) or (not safe_native("CAM::DOES_CAM_EXIST", active_cam)) then
    active_cam = nil
    create_rig_cam(pos, target, fov)
  else
    safe_native("CAM::SET_CAM_COORD", active_cam, pos, false)
    safe_native("CAM::SET_CAM_FOV", active_cam, fov)
    safe_native("CAM::POINT_CAM_AT_COORD", active_cam, target)
    safe_native("CAM::SET_CAM_ACTIVE", active_cam, true)
    safe_native("CAM::RENDER_SCRIPT_CAMS", true, false, 0, true, false, 0)
  end
  if active_cam and roll_deg and math.abs(roll_deg) > 0.05 then
    wait_frames(2)
    local r = safe_native("CAM::GET_CAM_ROT", active_cam, 2)
    if r then
      safe_native("CAM::STOP_CAM_POINTING", active_cam)
      -- RAGE 9 CAM::SET_CAM_ROT expects radians (consistent with GET_CAM_ROT)
      safe_native("CAM::SET_CAM_ROT", active_cam, {x = r.x, y = math.rad(roll_deg), z = r.z}, 2, false)
    end
  end
  return active_cam
end

local function set_rig_cam_euler(pos, pitch_deg, roll_deg, yaw_deg, fov)
  if not active_cam then
    create_rig_cam(pos, {x = pos.x, y = pos.y + 1.0, z = pos.z}, fov)
  end
  if active_cam then
    safe_native("CAM::STOP_CAM_POINTING", active_cam)
    safe_native("CAM::SET_CAM_COORD", active_cam, pos, false)
    safe_native("CAM::SET_CAM_FOV", active_cam, fov)
    safe_native("CAM::SET_CAM_ROT", active_cam, {x = math.rad(pitch_deg), y = math.rad(roll_deg), z = math.rad(yaw_deg)}, 2, false)
  end
  return active_cam
end

local function destroy_rig_cam()
  if active_cam then
    safe_native("CAM::RENDER_SCRIPT_CAMS", false, false, 0, true, false, 0)
    safe_native("CAM::SET_CAM_ACTIVE", active_cam, false)
    safe_native("CAM::DESTROY_CAM", active_cam, false)
    active_cam = nil
  end
end

local function orbit_position(center, heading_rad, azim_deg, elev_deg, dist_m)
  local a = heading_rad + math.rad(azim_deg)
  local e = math.rad(elev_deg)
  local horiz = dist_m * math.cos(e)
  -- In RAGE, heading=0 faces +Y; forward = (-sin(h), cos(h))
  local fx = -math.sin(a)
  local fy =  math.cos(a)
  return {
    x = center.x + fx * horiz,
    y = center.y + fy * horiz,
    z = center.z + dist_m * math.sin(e),
  }
end

local function safe_orbit_position(center, heading_rad, azim_deg, elev_deg, dist_m, target_z_off)
  local tgt = {x = center.x, y = center.y, z = center.z + (target_z_off or 0.10)}
  local min_safe = (dist_m < 0.9) and math.max(0.28, dist_m * 0.65) or 0.78
  local az_offsets = {0.0, 25.0, -25.0, 50.0, -50.0, 85.0, -85.0, 130.0, -130.0, 180.0}
  local best_pos, best_clear, best_clipped = nil, -1.0, false

  local function cam_halo_clear(pt)
    if dist_m < 0.9 then return true end
    for _, ang in ipairs({0.0, 1.5708, 3.1416, 4.7124}) do
      local endp = {x = pt.x + math.cos(ang) * 0.42, y = pt.y + math.sin(ang) * 0.42, z = pt.z}
      local h = vh.raycast(pt, endp, {options = 7, flags = -1})
      if h and h.pos then return false end
    end
    return true
  end

  for _, daz in ipairs(az_offsets) do
    local cand = orbit_position(center, heading_rad, azim_deg + daz, elev_deg, dist_m)
    local hit = vh.raycast(tgt, cand, {options = 7, flags = -1})
    if not (hit and hit.pos) and cam_halo_clear(cand) then
      return cand, (daz ~= 0.0)
    end
    local dx, dy, dz = cand.x - tgt.x, cand.y - tgt.y, cand.z - tgt.z
    local full_len = math.sqrt(dx*dx + dy*dy + dz*dz)
    if hit and hit.pos then
      local hx, hy, hz = hit.pos.x - tgt.x, hit.pos.y - tgt.y, hit.pos.z - tgt.z
      local hit_len = math.sqrt(hx*hx + hy*hy + hz*hz)
      if full_len > 0.2 and hit_len >= full_len - 0.12 and cam_halo_clear(cand) then
        return cand, (daz ~= 0.0)
      end
      if hit_len >= min_safe and hit_len > best_clear then
        local safe_len = math.max(min_safe, hit_len - 0.28)
        local s = safe_len / math.max(full_len, 0.01)
        best_clear = hit_len
        best_pos = {x = tgt.x + dx * s, y = tgt.y + dy * s, z = tgt.z + dz * s}
        best_clipped = true
      end
    elseif best_pos == nil then
      best_pos = cand
      best_clipped = true
    end
  end
  if best_pos then
    return best_pos, best_clipped
  end
  return orbit_position(center, heading_rad, azim_deg, elev_deg + 18.0, dist_m), true
end

-- 360-degree 8-ray cylindrical anti-clipping clearance probe (waist + chest + ground + headroom)
local function probe_spot_clearance(pt, req_radius)
  local r_req = req_radius or 1.05
  -- 1. Find exact ground directly below pt (avoid rooftop jumps >1.2m)
  local ghit = vh.raycast({x = pt.x, y = pt.y, z = pt.z + 1.3}, {x = pt.x, y = pt.y, z = pt.z - 2.5}, {options = 7, flags = -1})
  if not (ghit and ghit.pos) then return false, 0.0, pt.z end
  local gz = ghit.pos.z
  if math.abs(gz - pt.z) > 1.35 then return false, 0.0, gz end
  -- 2. Headroom check (no low shutters, overhangs, or enclosed trunks!)
  local hhit = vh.raycast({x = pt.x, y = pt.y, z = gz + 0.35}, {x = pt.x, y = pt.y, z = gz + 2.25}, {options = 7, flags = -1})
  if hhit and hhit.pos then return false, 0.0, gz end
  -- 3. 8 radial rays at BOTH waist (gz+0.80) and chest (gz+1.45) to forbid walls, shutters, fences, pillars, cars!
  local min_clear = r_req + 0.5
  for k = 0, 7 do
    local a = k * 0.78539816
    local dx, dy = math.cos(a) * (r_req + 0.15), math.sin(a) * (r_req + 0.15)
    for _, zh in ipairs({0.80, 1.45}) do
      local p0 = {x = pt.x, y = pt.y, z = gz + zh}
      local p1 = {x = pt.x + dx, y = pt.y + dy, z = gz + zh}
      local hit = vh.raycast(p0, p1, {options = 7, flags = -1})
      if hit and hit.pos then
        local d = math.sqrt((hit.pos.x - p0.x)^2 + (hit.pos.y - p0.y)^2)
        if d < min_clear then min_clear = d end
        if d < r_req then return false, d, gz end
      end
    end
  end
  return true, min_clear, gz + 0.04
end

-- Check mutual line-of-sight between two world points at waist & chest height (no counter/fence/wall between actors!)
local function has_clear_los(p1, p2)
  for _, zh in ipairs({0.85, 1.40}) do
    local a = {x = p1.x, y = p1.y, z = p1.z + zh}
    local b = {x = p2.x, y = p2.y, z = p2.z + zh}
    local hit = vh.raycast(a, b, {options = 7, flags = -1})
    if hit and hit.pos then
      local full = math.sqrt((b.x - a.x)^2 + (b.y - a.y)^2 + (b.z - a.z)^2)
      local hd = math.sqrt((hit.pos.x - a.x)^2 + (hit.pos.y - a.y)^2 + (hit.pos.z - a.z)^2)
      if hd < full - 0.18 then return false end
    end
  end
  return true
end

local function play_scenario(ped, hash, play_enter)
  safe_native("TASK::CLEAR_PED_TASKS", ped, true, false)
  local h = safe_native("ENTITY::GET_ENTITY_HEADING", ped) or 0.0
  local do_enter = (play_enter ~= false)
  safe_native("TASK::TASK_START_SCENARIO_IN_PLACE_HASH", ped, hash, -1, do_enter, 0, h, false)
end

-- Anatomical 15-bone finger-wrap presets (degrees) for authentic hand-object grasp curvature via vh.bones
local function apply_finger_grasp(ped, hand_side, archetype)
  local pfx = (hand_side == "L") and "SKEL_L_FINGER" or "SKEL_R_FINGER"
  local s = (hand_side == "L") and 1.0 or 1.0
  local curl_base, curl_mid, curl_tip, thumb_curl = 34.0, 48.0, 32.0, 26.0
  if archetype == "palm_flat" then
    curl_base, curl_mid, curl_tip, thumb_curl = 14.0, 18.0, 12.0, 16.0
  elseif archetype == "bimanual_box" then
    curl_base, curl_mid, curl_tip, thumb_curl = 20.0, 28.0, 20.0, 22.0
  elseif archetype == "tool_handle" then
    curl_base, curl_mid, curl_tip, thumb_curl = 42.0, 58.0, 38.0, 30.0
  elseif archetype == "hanging_carry" then
    curl_base, curl_mid, curl_tip, thumb_curl = 48.0, 62.0, 42.0, 24.0
  elseif archetype == "long_shaft" then
    curl_base, curl_mid, curl_tip, thumb_curl = 38.0, 52.0, 34.0, 28.0
  end
  local blist = {
    {bone = pfx .. "00", rot = {0.0, 14.0 * s, thumb_curl}},
    {bone = pfx .. "01", rot = {0.0, 6.0 * s, thumb_curl * 1.1}},
    {bone = pfx .. "02", rot = {0.0, 0.0, thumb_curl * 0.8}},
  }
  for fi = 1, 4 do
    local f_scale = (fi == 1 and archetype == "tool_handle") and 0.72 or (0.95 + 0.06 * fi)
    blist[#blist + 1] = {bone = pfx .. tostring(fi) .. "0", rot = {0.0, 0.0, curl_base * f_scale}}
    blist[#blist + 1] = {bone = pfx .. tostring(fi) .. "1", rot = {0.0, 0.0, curl_mid * f_scale}}
    blist[#blist + 1] = {bone = pfx .. tostring(fi) .. "2", rot = {0.0, 0.0, curl_tip * f_scale}}
  end
  return pcall(vh.bones, ped, blist)
end

-- Check whether a ped currently has any engine-spawned scenario/attached prop in hand
local function find_ped_attached_prop(ped)
  local pos = safe_native("ENTITY::GET_ENTITY_COORDS", ped, true)
  if not pos then return nil end
  local near_o = vh.nearby("object", pos, 1.8) or {}
  local ped_s = tostring(ped)
  for _, o in ipairs(near_o) do
    local att = safe_native("ENTITY::GET_ENTITY_ATTACHED_TO", o)
    if att and att ~= 0 and tostring(att) == ped_s then
      return o
    end
  end
  return nil
end

local function play_clip(ped, dict, clip, loop)
  safe_native("TASK::CLEAR_PED_TASKS", ped, true, false)
  local ok, why = vh.anim.play(ped, dict, clip, {loop = loop})
  local tries = 0
  while not ok and why == "loading" and tries < 90 do
    vh.wait(0)
    tries = tries + 1
    ok, why = vh.anim.play(ped, dict, clip, {loop = loop})
  end
  if not ok then
    log("WARN anim.play failed " .. dict .. "/" .. clip .. ": " .. tostring(why))
  end
  return ok
end

local function find_human_npc_key(preferred_patterns)
  local list = vh.peds() or {}
  for _, pat in ipairs(preferred_patterns) do
    for _, entry in ipairs(list) do
      local n = string.lower(entry.name or "")
      if n:find(pat, 1, true) and not n:find("a_c_", 1, true) then
        return entry.key, entry.name
      end
    end
  end
  -- Fallback: any a_m_y_ or a_f_y_ human ped
  for _, entry in ipairs(list) do
    local n = string.lower(entry.name or "")
    if n:sub(1, 6) == "a_f_y_" or n:sub(1, 6) == "a_m_y_" then
      return entry.key, entry.name
    end
  end
  return nil, nil
end

-- Capture a frozen multi-view pose with multi-pass depth-difference instance masking!
local function capture_frozen_multiview(seq_name, action_label, center_fn, base_heading, actors, views)
  local out_dir = RAW_ROOT .. "\\" .. seq_name
  -- Freeze scene & actors so all views & mask passes see the EXACT SAME pose!
  for _, a in ipairs(actors) do
    safe_native("ENTITY::FREEZE_ENTITY_POSITION", a.ped, true)
  end
  safe_native("MISC::SET_TIME_SCALE", 0.0)
  wait_frames(8)

  local center = center_fn()
  for vi, v in ipairs(views) do
    local cpos = orbit_position(center, base_heading, v.azim, v.elev, v.dist)
    local target = {x = center.x, y = center.y, z = center.z + (v.z_off or 0.15)}
    move_rig_cam(cpos, target, v.fov or 45.0)
    -- Allow Ray Reconstruction / TAA to converge cleanly on the new camera angle
    wait_frames(18)

    local cam_cfg = {pos = cpos, target = target, fov = v.fov or 45.0, azim_deg = v.azim, elev_deg = v.elev, dist_m = v.dist}
    local prefix = string.format("v%02d_az%03d_el%+03d", vi, math.floor(v.azim), math.floor(v.elev))

    -- Pass 0: ALL actors visible -> Full G-Buffer + RGB + Skeletons
    local meta = build_frame_meta(seq_name, action_label, cam_cfg, actors)
    trigger_and_wait_capture("full", out_dir, prefix, meta)

    -- Pass 1..K: Hide each actor individually for 100% pixel-exact depth-difference instance mask!
    for _, a in ipairs(actors) do
      safe_native("ENTITY::SET_ENTITY_VISIBLE", a.ped, false)
      wait_frames(8)
      trigger_and_wait_capture("mask", out_dir, prefix .. "_hide_id" .. tostring(a.instance_id), nil)
      safe_native("ENTITY::SET_ENTITY_VISIBLE", a.ped, true)
      wait_frames(4)
    end
    log(string.format("Captured %s/%s (%d actors, %d mask passes)", seq_name, prefix, #actors, #actors))
  end

  -- Unfreeze scene & actors
  safe_native("MISC::SET_TIME_SCALE", 1.0)
  for _, a in ipairs(actors) do
    safe_native("ENTITY::FREEZE_ENTITY_POSITION", a.ped, false)
    safe_native("ENTITY::SET_ENTITY_VISIBLE", a.ped, true)
  end
  wait_frames(6)
end

-- Capture continuous dynamic temporal sequence (live Optical Flow + moving 3D/2D skeletons)
local function capture_dynamic_sequence(seq_name, action_label, center_fn, base_heading, actors, cam_view, num_frames, stride_frames)
  local out_dir = RAW_ROOT .. "\\" .. seq_name
  safe_native("MISC::SET_TIME_SCALE", 1.0)
  local center = center_fn()
  local cpos = orbit_position(center, base_heading, cam_view.azim, cam_view.elev, cam_view.dist)
  local target = {x = center.x, y = center.y, z = center.z + (cam_view.z_off or 0.15)}
  move_rig_cam(cpos, target, cam_view.fov or 45.0)
  wait_frames(12)

  for fi = 1, num_frames do
    local cur_center = center_fn()
    local cur_target = {x = cur_center.x, y = cur_center.y, z = cur_center.z + (cam_view.z_off or 0.15)}
    move_rig_cam(cpos, cur_target, cam_view.fov or 45.0)
    local cam_cfg = {pos = cpos, target = cur_target, fov = cam_view.fov or 45.0, azim_deg = cam_view.azim, elev_deg = cam_view.elev, dist_m = cam_view.dist}
    local prefix = string.format("f%03d", fi)
    local meta = build_frame_meta(seq_name, action_label, cam_cfg, actors)
    trigger_and_wait_capture("full", out_dir, prefix, meta)
    wait_frames(stride_frames)
  end
  log(string.format("Captured dynamic %s (%d frames)", seq_name, num_frames))
end

local spawned_peds = {}
local spawned_objects = {}
local function cleanup_spawned()
  for _, p in ipairs(spawned_peds) do
    pcall(vh.bone_rotation_clear, p)
    pcall(vh.bone_transform_clear, p)
    pcall(vh.delete_entity, p)
  end
  spawned_peds = {}
  for _, o in ipairs(spawned_objects) do
    pcall(vh.delete_entity, o)
  end
  spawned_objects = {}
end

local function cleanup_all()
  safe_native("MISC::SET_TIME_SCALE", 1.0)
  destroy_rig_cam()
  set_hud_hidden(false)
  local me = safe_native("PLAYER::PLAYER_PED_ID")
  if me then
    pcall(vh.bone_rotation_clear, me)
    pcall(vh.bone_transform_clear, me)
    safe_native("ENTITY::FREEZE_ENTITY_POSITION", me, false)
    safe_native("ENTITY::SET_ENTITY_VISIBLE", me, true)
    safe_native("TASK::CLEAR_PED_TASKS", me, true, false)
  end
  cleanup_spawned()
end

vh.on_unload(cleanup_all)

local function run_capture_session()
  log("=== Research Capture Session Starting ===")
  -- Wait until player ped exists in 3D world
  local me = nil
  for _ = 1, 900 do
    me = safe_native("PLAYER::PLAYER_PED_ID")
    if me and safe_native("ENTITY::DOES_ENTITY_EXIST", me) then
      local pos = safe_native("ENTITY::GET_ENTITY_COORDS", me, true)
      if pos and (math.abs(pos.x) > 1.0 or math.abs(pos.y) > 1.0) then
        break
      end
    end
    vh.wait(0)
  end
  if not me then
    log("ERR: player ped never appeared!")
    vh.write_file("session_status.txt", "error|no_player\n")
    return
  end

  log("Player ped detected: " .. tostring(me) .. "; waiting for ResearchGBuffer.dll...")
  local gb_ok = wait_gbuffer_ready(600)
  log("ResearchGBuffer.dll ready = " .. tostring(gb_ok))
  if not gb_ok then
    vh.write_file("session_status.txt", "error|no_gbuffer_hook\n")
    return
  end

  -- Let game finish streaming initial world & Ray Reconstruction warm-up
  wait_frames(90)

  -- If in vehicle, step out onto foot
  if not safe_native("PED::IS_PED_ON_FOOT", me) then
    safe_native("TASK::TASK_LEAVE_ANY_VEHICLE", me, 0, 16)
    wait_frames(60)
  end

  -- Set bright clear midday sun for clean lighting & high-contrast shadows
  safe_native("CLOCK::SET_CLOCK_TIME", 12, 30, 0, false)
  safe_native("CLOCK::PAUSE_CLOCK", true, false)
  set_hud_hidden(true)

  -- Clear any held weapons so bare hands/fingers are clearly visible
  safe_native("WEAPON::SET_CURRENT_PED_WEAPON", me, vh.joaat("WEAPON_UNARMED"), true, 0, false, false, 0)
  wait_frames(15)

  local base_pos = safe_native("ENTITY::GET_ENTITY_COORDS", me, true)
  local base_h = safe_native("ENTITY::GET_ENTITY_HEADING", me) or 0.0
  log(string.format("Capture origin: (%.2f, %.2f, %.2f) heading=%.2f rad", base_pos.x, base_pos.y, base_pos.z, base_h))

  local function me_center()
    local p = safe_native("PED::GET_PED_BONE_COORDS", me, BONE_TAGS["SKEL_SPINE2"], {x = 0, y = 0, z = 0})
    if p and (math.abs(p.x) > 0.1 or math.abs(p.y) > 0.1) then return p end
    return safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or base_pos
  end

  local solo_actors = {{ped = me, role = "protagonist", instance_id = 1}}

  ------------------------------------------------------------------------------
  -- SEQUENCE 1: Protagonist Solo 8-View 360° Dome — Expressive Hip-Hop Dance
  ------------------------------------------------------------------------------
  log("--- SEQ 1: solo_multiview_dance (8 views + exact masks) ---")
  play_clip(me, "ambient@scenarios@stand@dance@hiphop@high@male_a@average@base", "base", true)
  wait_frames(75)
  capture_frozen_multiview("01_solo_multiview_dance", "stand_dance_hiphop_high", me_center, base_h, solo_actors, {
    {azim =   0, elev =  10, dist = 2.6, fov = 45, z_off = 0.05},
    {azim =  45, elev =  15, dist = 2.6, fov = 45, z_off = 0.05},
    {azim =  90, elev =  12, dist = 2.6, fov = 45, z_off = 0.05},
    {azim = 135, elev =  24, dist = 2.8, fov = 45, z_off = 0.05},
    {azim = 180, elev =  10, dist = 2.6, fov = 45, z_off = 0.05},
    {azim = 225, elev =  24, dist = 2.8, fov = 45, z_off = 0.05},
    {azim = 270, elev =   8, dist = 2.6, fov = 45, z_off = 0.05},
    {azim = 315, elev =  -4, dist = 2.5, fov = 45, z_off = 0.10},
  })

  ------------------------------------------------------------------------------
  -- SEQUENCE 2: Protagonist Solo Selfie / Phone Close-Up (Hand & Face Articulation!)
  ------------------------------------------------------------------------------
  log("--- SEQ 2: solo_hand_closeup_selfie (4 views + exact masks) ---")
  play_scenario(me, 0x966B6182) -- stand cellphone camera selfie male average
  wait_frames(110)
  capture_frozen_multiview("02_solo_hand_closeup_selfie", "stand_cellphone_selfie", me_center, base_h, solo_actors, {
    {azim =   0, elev =  12, dist = 1.45, fov = 42, z_off = 0.25},
    {azim =  40, elev =  15, dist = 1.45, fov = 42, z_off = 0.25},
    {azim = 320, elev =  10, dist = 1.45, fov = 42, z_off = 0.25},
    {azim =  15, elev =  25, dist = 2.40, fov = 45, z_off = 0.05},
  })

  ------------------------------------------------------------------------------
  -- SEQUENCE 3: Protagonist Solo Squat / Kneel Full-Body Pose (4 views + masks)
  ------------------------------------------------------------------------------
  log("--- SEQ 3: solo_squat_pose (4 views + exact masks) ---")
  play_scenario(me, 0x42ABB12B) -- squat ground male average
  wait_frames(110)
  capture_frozen_multiview("03_solo_squat_pose", "squat_ground", me_center, base_h, solo_actors, {
    {azim =   0, elev =  18, dist = 2.3, fov = 45, z_off = -0.15},
    {azim =  90, elev =  15, dist = 2.3, fov = 45, z_off = -0.15},
    {azim = 180, elev =  22, dist = 2.4, fov = 45, z_off = -0.15},
    {azim = 270, elev =  12, dist = 2.3, fov = 45, z_off = -0.15},
  })

  ------------------------------------------------------------------------------
  -- SEQUENCE 4: Protagonist Solo Dynamic Motion (10 live temporal frames + Flow!)
  ------------------------------------------------------------------------------
  log("--- SEQ 4: solo_dynamic_dance (10 live frames w/ optical flow) ---")
  play_clip(me, "ambient@scenarios@stand@dance@hiphop@high@male_a@average@base", "base", true)
  wait_frames(30)
  capture_dynamic_sequence("04_solo_dynamic_dance", "stand_dance_hiphop_dynamic", me_center, base_h, solo_actors,
    {azim = 25, elev = 12, dist = 2.7, fov = 45, z_off = 0.05}, 10, 4)

  ------------------------------------------------------------------------------
  -- SPAWN NPC PARTNER FOR TWO-PERSON INTERACTIONS!
  ------------------------------------------------------------------------------
  log("--- Spawning NPC partner for Human-Human Interaction sequences ---")
  safe_native("TASK::CLEAR_PED_TASKS", me, true, false)
  wait_frames(10)

  local npc_key, npc_name = find_human_npc_key({
    "a_f_y_beach", "a_f_y_tourist", "a_f_y_", "a_m_y_tourist", "a_m_y_beach", "a_m_y_"
  })
  log("Selected NPC model: " .. tostring(npc_name) .. " (" .. tostring(npc_key) .. ")")

  local npc = nil
  if npc_key then
    -- Spawn NPC 1.35 m directly in front of protagonist
    local spawn_at = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", me, {x = 0.0, y = 1.35, z = 0.0})
    local opp_heading = (base_h + math.pi) % (2.0 * math.pi)
    npc = vh.spawn_ped(npc_key, spawn_at, opp_heading)
    if npc then
      spawned_peds[#spawned_peds + 1] = npc
      vh.entity_owner(npc, "research_capture")
      safe_native("PED::SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", npc, true)
      safe_native("ENTITY::SET_ENTITY_INVINCIBLE", npc, true)
      safe_native("ENTITY::SET_ENTITY_INVINCIBLE", me, true)
      safe_native("TASK::TASK_TURN_PED_TO_FACE_ENTITY", npc, me, 2000, 0.0, 0.0, 0.0)
      safe_native("TASK::TASK_TURN_PED_TO_FACE_ENTITY", me, npc, 2000, 0.0, 0.0, 0.0)
      wait_frames(60)
      log("Spawned NPC partner successfully: " .. tostring(npc))
    else
      log("WARN: vh.spawn_ped returned nil")
    end
  end

  if npc and safe_native("ENTITY::DOES_ENTITY_EXIST", npc) then
    local duo_actors = {
      {ped = me,  role = "protagonist", instance_id = 1},
      {ped = npc, role = "npc_partner", instance_id = 2},
    }

    local function duo_center()
      local p1 = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or base_pos
      local p2 = safe_native("ENTITY::GET_ENTITY_COORDS", npc, true) or base_pos
      return {x = 0.5 * (p1.x + p2.x), y = 0.5 * (p1.y + p2.y), z = 0.5 * (p1.z + p2.z)}
    end

    ----------------------------------------------------------------------------
    -- SEQUENCE 5: Duo Face-to-Face Interaction 6-View 360° Dome (Separate Masks!)
    ----------------------------------------------------------------------------
    log("--- SEQ 5: duo_multiview_social (6 views + per-person exact masks) ---")
    play_clip(me,  "ambient@scenarios@stand@dance@hiphop@med@male_a@average@base", "base", true)
    play_clip(npc, "ambient@scenarios@stand@dance@hiphop@med@female_a@average@base", "base", true)
    wait_frames(75)
    capture_frozen_multiview("05_duo_multiview_social", "duo_face_to_face_dance", duo_center, base_h, duo_actors, {
      {azim =  90, elev =  12, dist = 3.2, fov = 48, z_off = 0.10},
      {azim = 135, elev =  18, dist = 3.2, fov = 48, z_off = 0.10},
      {azim = 225, elev =  18, dist = 3.2, fov = 48, z_off = 0.10},
      {azim = 270, elev =  10, dist = 3.2, fov = 48, z_off = 0.10},
      {azim =  45, elev =  28, dist = 3.5, fov = 48, z_off = 0.10},
      {azim = 315, elev =  -4, dist = 3.0, fov = 48, z_off = 0.15},
    })

    ----------------------------------------------------------------------------
    -- SEQUENCE 6: Duo Close-Range Gesture / Arms-Crossed + Phone Interaction
    ----------------------------------------------------------------------------
    log("--- SEQ 6: duo_closeup_interaction (4 views + per-person exact masks) ---")
    local close_at = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", me, {x = 0.0, y = 1.00, z = 0.0})
    safe_native("ENTITY::SET_ENTITY_COORDS", npc, close_at, false, false, false, false, -1.0)
    safe_native("ENTITY::SET_ENTITY_HEADING", npc, (base_h + math.pi) % (2.0 * math.pi))
    wait_frames(15)
    play_scenario(me,  0x240964F6) -- stand armscrossed male average
    play_scenario(npc, 0xF7356024) -- stand cellphone camera male average
    wait_frames(100)
    capture_frozen_multiview("06_duo_closeup_interaction", "duo_armscrossed_and_camera", duo_center, base_h, duo_actors, {
      {azim =  80, elev =  14, dist = 2.2, fov = 46, z_off = 0.20},
      {azim = 260, elev =  14, dist = 2.2, fov = 46, z_off = 0.20},
      {azim = 115, elev =  26, dist = 2.5, fov = 46, z_off = 0.15},
      {azim = 295, elev =   8, dist = 2.2, fov = 46, z_off = 0.20},
    })

    ----------------------------------------------------------------------------
    -- SEQUENCE 7: Duo Dynamic Close-Quarters Combat / Physical Interaction (10 frames)
    ----------------------------------------------------------------------------
    log("--- SEQ 7: duo_dynamic_interaction (10 live frames w/ optical flow) ---")
    safe_native("TASK::CLEAR_PED_TASKS", me, true, false)
    safe_native("TASK::CLEAR_PED_TASKS", npc, true, false)
    safe_native("PED::SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", npc, false)
    wait_frames(10)
    safe_native("TASK::TASK_COMBAT_PED", npc, me, 0, 16, 0, 0)
    safe_native("TASK::TASK_COMBAT_PED", me, npc, 0, 16, 0, 0)
    wait_frames(20)
    capture_dynamic_sequence("07_duo_dynamic_interaction", "duo_melee_physical_interaction", duo_center, base_h, duo_actors,
      {azim = 90, elev = 16, dist = 3.3, fov = 48, z_off = 0.10}, 10, 4)
  end

  cleanup_all()
  log("=== Research Capture Session COMPLETED cleanly! Total frames captured: " .. tostring(seq_counter) .. " ===")
  vh.write_file("session_status.txt", "done|" .. tostring(seq_counter) .. "\n")
end

-- Interactive Agent Director Loop (activated when agent_mode.txt exists)
-- Allows an external AI agent (agent_director.py) to interactively move cameras,
-- spawn NPCs, trigger actions/scenarios, freeze scenes, and shoot multi-modal frames live!
local function run_agent_director_loop()
  log("=== Interactive Agent Director Mode Starting ===")
  local me = nil
  for _ = 1, 900 do
    me = safe_native("PLAYER::PLAYER_PED_ID")
    if me and safe_native("ENTITY::DOES_ENTITY_EXIST", me) then
      local pos = safe_native("ENTITY::GET_ENTITY_COORDS", me, true)
      if pos and (math.abs(pos.x) > 1.0 or math.abs(pos.y) > 1.0) then break end
    end
    vh.wait(0)
  end
  if not me then
    log("ERR: Agent mode: player ped never appeared")
    return
  end
  -- Wait indefinitely (up to ~180s) until ResearchGBuffer.dll confirms FIRST live 3D NGX frame!
  local gb_ready = false
  for _ = 1, 200 do
    if wait_gbuffer_ready(60) then gb_ready = true; break end
  end
  log("Agent mode: gbuffer_ready=" .. tostring(gb_ready))
  wait_frames(90)
  set_hud_hidden(true)

  local role_map = {protagonist = {ped = me, role = "protagonist", instance_id = 1}}
  local prop_map = {}
  hide_protag = false
  local next_inst_id = 2
  local last_cmd_id = 0
  local cur_cam_cfg = {pos = {x=0,y=0,z=0}, target = {x=0,y=0,z=0}, fov = 45.0, azim_deg = 0, elev_deg = 12, dist_m = 2.6}

  local function active_actor_list()
    local list = {}
    for _, entry in pairs(role_map) do
      if entry.ped and safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
        if not (hide_protag and entry.role == "protagonist") then
          list[#list + 1] = entry
        end
      end
    end
    table.sort(list, function(a, b) return a.instance_id < b.instance_id end)
    return list
  end

  local function reply(cmd_id, ok, data)
    local out = data or {}
    out.cmd_id = cmd_id
    out.ok = ok
    vh.write_file("agent_resp.json", vh.json.encode(out))
  end

  vh.write_file("agent_ready.txt", "ready\n")
  log("Agent Director READY — listening for agent_cmd.json commands.")

  while true do
    vh.wait(0)
    local raw = vh.read_file("agent_cmd.json")
    if raw and #raw > 2 then
      local msg = vh.json.decode(raw)
      if msg and msg.cmd_id and msg.cmd_id ~= last_cmd_id then
        last_cmd_id = msg.cmd_id
        local cmd = msg.cmd
        me = safe_native("PLAYER::PLAYER_PED_ID") or me
        role_map.protagonist.ped = me

        if cmd == "status" then
          local pos = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x=0,y=0,z=0}
          local h = safe_native("ENTITY::GET_ENTITY_HEADING", me) or 0.0
          local cpos = safe_native("CAM::GET_FINAL_RENDERED_CAM_COORD") or pos
          local cfov = safe_native("CAM::GET_FINAL_RENDERED_CAM_FOV") or 45.0
          local roles = {}
          for _, a in ipairs(active_actor_list()) do roles[#roles + 1] = a.role end
          local near = vh.nearby("ped", pos, 15.0) or {}
          reply(msg.cmd_id, true, {
            protagonist_pos = {pos.x, pos.y, pos.z},
            protagonist_heading_rad = h,
            cam_pos = {cpos.x, cpos.y, cpos.z},
            cam_fov = cfov,
            actors = roles,
            nearby_peds_15m = #near,
          })

        elseif cmd == "clock" then
          safe_native("CLOCK::SET_CLOCK_TIME", msg.hour or 12, msg.minute or 30, 0, false)
          safe_native("CLOCK::PAUSE_CLOCK", msg.pause ~= false, false)
          reply(msg.cmd_id, true, {hour = msg.hour or 12, minute = msg.minute or 30})

        elseif cmd == "weather" then
          local wname = msg.weather or "EXTRASUNNY"
          safe_native("MISC::SET_WEATHER_TYPE", vh.joaat(wname), true, true, true, 0.0, false, false)
          safe_native("MISC::_SET_WEATHER_TYPE_FROZEN", msg.freeze ~= false)
          wait_frames(15)
          reply(msg.cmd_id, true, {weather = wname})

        elseif cmd == "freeze" then
          local on = (msg.on ~= false)
          for _, a in ipairs(active_actor_list()) do
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", a.ped, on)
          end
          safe_native("MISC::SET_TIME_SCALE", on and 0.0 or 1.0)
          wait_frames(4)
          reply(msg.cmd_id, true, {frozen = on})

        elseif cmd == "set_intent" then
          local r = msg.actor or "protagonist"
          actor_intents[r] = {
            intent = msg.intent or "",
            task = msg.task or "",
            sub_phase = msg.sub_phase or "",
            control_cmd = msg.control_cmd or "",
          }
          reply(msg.cmd_id, true, {actor = r, state = actor_intents[r]})

        elseif cmd == "weapon" then
          local entry = role_map[msg.actor or "protagonist"]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          else
            local spec = msg.weapon or "WEAPONSPEC_PISTOL_SERVICE_DEFAULT"
            local ok_w = false
            if spec == "UNARMED" then
              safe_native("WEAPON::SET_CURRENT_PED_WEAPON", entry.ped, vh.joaat("WEAPON_UNARMED"), true, 0, false, false, 0)
              ok_w = true
            else
              ok_w = vh.give_weapon(entry.ped, spec) == true
              wait_frames(15)
              local ok_a, alist = pcall(vh.ped_ammo, entry.ped)
              if ok_a and alist and #alist > 0 and msg.rounds ~= nil then
                pcall(vh.ped_ammo_set, entry.ped, alist[1].weapon, msg.rounds, msg.total or math.max(msg.rounds, 36))
              end
            end
            wait_frames(15)
            reply(msg.cmd_id, ok_w, {actor = entry.role, weapon = spec})
          end

        elseif cmd == "reload" then
          local entry = role_map[msg.actor or "protagonist"]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          else
            local ok_r = safe_native("WEAPON::MAKE_PED_RELOAD", entry.ped)
            safe_native("TASK::TASK_RELOAD_WEAPON", entry.ped, true)
            reply(msg.cmd_id, true, {actor = entry.role, make_reload = ok_r})
          end

        elseif cmd == "clear_npcs" then
          actor_intents = {}
          prop_map = {}
          hide_protag = false
          safe_native("MISC::SET_TIME_SCALE", 1.0)
          safe_native("ENTITY::FREEZE_ENTITY_POSITION", me, false)
          safe_native("ENTITY::SET_ENTITY_VISIBLE", me, true)
          pcall(vh.bone_rotation_clear, me)
          pcall(vh.bone_transform_clear, me)
          safe_native("TASK::CLEAR_PED_TASKS", me, true, false)
          cleanup_spawned()
          role_map = {protagonist = {ped = me, role = "protagonist", instance_id = 1}}
          next_inst_id = 2
          wait_frames(10)
          reply(msg.cmd_id, true, {cleared = true})

        elseif cmd == "hide_protagonist" then
          hide_protag = (msg.on ~= false)
          safe_native("ENTITY::SET_ENTITY_VISIBLE", me, not hide_protag)
          safe_native("ENTITY::FREEZE_ENTITY_POSITION", me, hide_protag)
          wait_frames(6)
          reply(msg.cmd_id, true, {hide_protagonist = hide_protag})

        elseif cmd == "teleport" then
          local p = msg.pos
          if p then
            safe_native("MISC::SET_TIME_SCALE", 1.0)
            destroy_rig_cam()
            local dst = {x = p[1], y = p[2], z = p[3]}
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", me, true)
            safe_native("STREAMING::NEW_LOAD_SCENE_START_SPHERE", dst, 90.0, 0)
            safe_native("STREAMING::REQUEST_COLLISION_AT_COORD", dst)
            safe_native("ENTITY::SET_ENTITY_COORDS", me, {x = dst.x, y = dst.y, z = dst.z + 2.0}, false, false, false, false, -1.0)
            for _ = 1, 180 do
              vh.wait(0)
              if safe_native("STREAMING::IS_LOAD_SCENE_LOADED") then break end
            end
            wait_frames(20)
            safe_native("STREAMING::NEW_LOAD_SCENE_STOP")

            local landed_via = "raw"
            if msg.use_pavement and nav and nav.pavement then
              local pv = nav.pavement(dst, msg.pavement_radius or 70.0)
              if pv then
                dst = {x = pv.x, y = pv.y, z = pv.z + 0.15}
                landed_via = "nav.pavement"
              end
            end
            if msg.ground_snap ~= false then
              local hit = vh.raycast({x = dst.x, y = dst.y, z = dst.z + 30.0}, {x = dst.x, y = dst.y, z = dst.z - 40.0}, {options = 7, flags = -1})
              if hit and hit.pos then
                dst.z = hit.pos.z + 0.08
                if landed_via == "raw" then landed_via = "raycast" end
              end
            end
            safe_native("ENTITY::SET_ENTITY_COORDS", me, dst, false, false, false, false, -1.0)
            if msg.heading_deg then
              safe_native("ENTITY::SET_ENTITY_HEADING", me, math.rad(msg.heading_deg))
            end
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", me, false)
            safe_native("WEAPON::SET_CURRENT_PED_WEAPON", me, vh.joaat("WEAPON_UNARMED"), true, 0, false, false, 0)
            wait_frames(55)
            local nowp = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or dst
            local near = vh.nearby("ped", nowp, 15.0) or {}
            reply(msg.cmd_id, true, {pos = {nowp.x, nowp.y, nowp.z}, landed_via = landed_via, nearby_peds_15m = #near})
          else
            reply(msg.cmd_id, false, {error = "missing pos"})
          end

        elseif cmd == "find_clear_stage" then
          local basep = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x=0, y=0, z=0}
          local sep = msg.sep_m or 1.65
          local wall_r = msg.wall_margin or 1.05
          local cam_d = msg.cam_dist or 2.55
          local half = 0.5 * sep
          local found = nil
          local radii = {0.0, 2.0, 4.0, 6.5}
          local dirs = {0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978}
          local axes = {0.0, 0.7854, 1.5708, 2.3562}
          for _, rad in ipairs(radii) do
            if found then break end
            local d_list = (rad == 0.0) and {0.0} or dirs
            for _, da in ipairs(d_list) do
              if found then break end
              local cx = basep.x + math.cos(da) * rad
              local cy = basep.y + math.sin(da) * rad
              local cz = basep.z
              for _, ax in ipairs(axes) do
                local ux, uy = math.cos(ax), math.sin(ax)
                local c1 = {x = cx - ux * half, y = cy - uy * half, z = cz}
                local c2 = {x = cx + ux * half, y = cy + uy * half, z = cz}
                local ok1, clr1, gz1 = probe_spot_clearance(c1, wall_r)
                if ok1 then
                  local ok2, clr2, gz2 = probe_spot_clearance(c2, wall_r)
                  if ok2 and math.abs(gz1 - gz2) <= 0.25 then
                    local p1 = {x = c1.x, y = c1.y, z = gz1}
                    local p2 = {x = c2.x, y = c2.y, z = gz2}
                    if has_clear_los(p1, p2) then
                      local mid = {x = 0.5*(p1.x+p2.x), y = 0.5*(p1.y+p2.y), z = 0.5*(p1.z+p2.z)}
                      -- Verify unobstructed perpendicular camera vantage on +normal or -normal side!
                      local nx, ny = -uy, ux
                      for _, sign in ipairs({1.0, -1.0}) do
                        local cam_pt = {x = mid.x + nx * sign * cam_d, y = mid.y + ny * sign * cam_d, z = mid.z + 1.45}
                        local m_tgt = {x = mid.x, y = mid.y, z = mid.z + 0.95}
                        local ch = vh.raycast(m_tgt, cam_pt, {options = 7, flags = -1})
                        if not (ch and ch.pos) then
                          -- In RAGE heading=0 faces +Y; heading to face (dx, dy) is atan2(-dx, dy)
                          local h1 = math.atan(-(p2.x - p1.x), (p2.y - p1.y)) % (2.0 * math.pi)
                          local h2 = math.atan(-(p1.x - p2.x), (p1.y - p2.y)) % (2.0 * math.pi)
                          found = {
                            p1 = {p1.x, p1.y, p1.z},
                            p2 = {p2.x, p2.y, p2.z},
                            mid = {mid.x, mid.y, mid.z},
                            cam_pos = {cam_pt.x, cam_pt.y, cam_pt.z},
                            cam_lookat = {mid.x, mid.y, mid.z + 0.92},
                            cam_pos_alt = {mid.x + (nx*sign*0.75 + ux*0.66)*cam_d, mid.y + (ny*sign*0.75 + uy*0.66)*cam_d, mid.z + 1.55},
                            heading1_rad = h1,
                            heading2_rad = h2,
                            min_clearance_m = math.floor(math.min(clr1, clr2) * 100) / 100,
                            z_diff_m = math.floor(math.abs(gz1 - gz2) * 1000) / 1000,
                          }
                          break
                        end
                      end
                    end
                  end
                end
                if found then break end
              end
            end
          end
          if found then
            reply(msg.cmd_id, true, found)
          else
            reply(msg.cmd_id, false, {error = "no obstacle-free flat stage within 6.5m"})
          end

        elseif cmd == "find_clear_multi_stage" then
          local basep = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x=0, y=0, z=0}
          local n_actors = math.max(2, math.min(4, math.floor(msg.num_actors or 4)))
          local sep = (msg.min_sep or msg.sep_m or 1.65) + 0.0
          local wall_r = (msg.wall_margin or 1.20) + 0.0
          local layout = msg.layout or "quad_zone"
          local approach_d = (msg.approach_dist or 4.0) + 0.0
          local default_cam_d = (layout == "corridor_shop") and 3.40 or ((n_actors >= 3) and 4.25 or 2.85)
          local cam_d = (msg.cam_dist or default_cam_d) + 0.0
          local cam_h = (n_actors >= 3) and 1.78 or 1.48

          -- Local (du along stage axis u, dn along camera-facing normal cam_dir) offsets
          local local_offsets = {}
          if layout == "corridor_shop" then
            if n_actors == 2 then
              local_offsets = {{-0.50 * sep, 0.0}, {0.50 * sep, 0.0}}
            elseif n_actors == 3 then
              local_offsets = {{-0.50 * sep, 0.0}, {0.50 * sep, 0.0}, {-1.35 * sep, -0.58 * sep}}
            else
              local_offsets = {{-0.50 * sep, 0.0}, {0.50 * sep, 0.0}, {-1.35 * sep, -0.58 * sep}, {1.35 * sep, -0.58 * sep}}
            end
          elseif layout == "semicircle" then
            if n_actors == 2 then
              local_offsets = {{-0.55 * sep, 0.0}, {0.55 * sep, 0.0}}
            elseif n_actors == 3 then
              local r3 = 0.86 * sep
              local s75, c75 = math.sin(math.rad(75)), math.cos(math.rad(75))
              local_offsets = {
                {-r3 * s75, -r3 * c75 + 0.40 * sep},
                {0.0,       -r3       + 0.40 * sep},
                { r3 * s75, -r3 * c75 + 0.40 * sep},
              }
            else
              local r4 = 1.24 * sep
              local s75, c75 = math.sin(math.rad(75)), math.cos(math.rad(75))
              local s25, c25 = math.sin(math.rad(25)), math.cos(math.rad(25))
              local_offsets = {
                {-r4 * s75, -r4 * c75 + 0.58 * sep},
                {-r4 * s25, -r4 * c25 + 0.58 * sep},
                { r4 * s25, -r4 * c25 + 0.58 * sep},
                { r4 * s75, -r4 * c75 + 0.58 * sep},
              }
            end
          else -- "quad_zone"
            if n_actors == 2 then
              local_offsets = {{-0.55 * sep, 0.0}, {0.55 * sep, 0.0}}
            elseif n_actors == 3 then
              local_offsets = {{-0.85 * sep, 0.25 * sep}, {0.0, -0.68 * sep}, {0.85 * sep, 0.25 * sep}}
            else
              local_offsets = {
                {-1.05 * sep,  0.38 * sep},
                {-0.54 * sep, -0.66 * sep},
                { 0.54 * sep, -0.66 * sep},
                { 1.05 * sep,  0.38 * sep},
              }
            end
          end

          local found = nil
          local radii = {0.0, 2.5, 5.5, 8.5, 11.5}
          local dirs = {0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978}
          local axes = (layout == "corridor_shop")
            and {0.0, 0.7854, 1.5708, 2.3562, 3.1416, 3.9270, 4.7124, 5.4978}
            or  {0.0, 0.7854, 1.5708, 2.3562}

          for _, rad in ipairs(radii) do
            if found then break end
            if rad > 0.0 then vh.wait(0) end
            local d_list = (rad == 0.0) and {0.0} or dirs
            for _, da in ipairs(d_list) do
              if found then break end
              local cx = basep.x + math.cos(da) * rad
              local cy = basep.y + math.sin(da) * rad
              local cz = basep.z
              for _, ax in ipairs(axes) do
                if found then break end
                local ux, uy = math.cos(ax), math.sin(ax)
                local nx, ny = -uy, ux
                for _, sign in ipairs({1.0, -1.0}) do
                  local cdx, cdy = nx * sign, ny * sign
                  local pts = {}
                  local min_clr = 99.0
                  local min_z, max_z = 1e9, -1e9
                  local all_ok = true
                  for i = 1, n_actors do
                    local du, dn = local_offsets[i][1], local_offsets[i][2]
                    local cand = {
                      x = cx + ux * du + cdx * dn,
                      y = cy + uy * du + cdy * dn,
                      z = cz,
                    }
                    local ok_p, clr_p, gz_p = probe_spot_clearance(cand, wall_r)
                    if not ok_p then
                      all_ok = false
                      break
                    end
                    if clr_p < min_clr then min_clr = clr_p end
                    if gz_p < min_z then min_z = gz_p end
                    if gz_p > max_z then max_z = gz_p end
                    if (max_z - min_z) > 0.25 then
                      all_ok = false
                      break
                    end
                    pts[i] = {x = cand.x, y = cand.y, z = gz_p}
                  end

                  -- Verify pairwise unobstructed LOS between all actors
                  if all_ok then
                    for i = 1, n_actors do
                      for j = i + 1, n_actors do
                        if not has_clear_los(pts[i], pts[j]) then
                          all_ok = false
                          break
                        end
                      end
                      if not all_ok then break end
                    end
                  end

                  if all_ok then
                    local sx, sy, sz = 0.0, 0.0, 0.0
                    for i = 1, n_actors do
                      sx = sx + pts[i].x
                      sy = sy + pts[i].y
                      sz = sz + pts[i].z
                    end
                    local sc = {x = sx / n_actors, y = sy / n_actors, z = sz / n_actors}

                    -- Verify unobstructed camera anchor with LOS to stage center and every actor
                    local cam_pt = {x = sc.x + cdx * cam_d, y = sc.y + cdy * cam_d, z = sc.z + cam_h}
                    local cam_ok = true
                    local ch_c = vh.raycast({x = sc.x, y = sc.y, z = sc.z + 0.95}, cam_pt, {options = 7, flags = -1})
                    if ch_c and ch_c.pos then
                      cam_ok = false
                    else
                      for i = 1, n_actors do
                        local ch_i = vh.raycast({x = pts[i].x, y = pts[i].y, z = pts[i].z + 1.05}, cam_pt, {options = 7, flags = -1})
                        if ch_i and ch_i.pos then
                          cam_ok = false
                          break
                        end
                      end
                    end

                    -- For corridor_shop, also verify a 4.0m obstacle-free flat walking approach corridor!
                    local approach_out = nil
                    local companion_out = nil
                    local depart_out = nil
                    local cam_app_pt = cam_pt
                    if cam_ok and layout == "corridor_shop" then
                      local app_cand = {
                        x = pts[1].x - ux * approach_d,
                        y = pts[1].y - uy * approach_d,
                        z = pts[1].z,
                      }
                      local ok_a, clr_a, gz_a = probe_spot_clearance(app_cand, math.max(0.95, wall_r - 0.15))
                      if not ok_a or math.abs(gz_a - sc.z) > 0.30 then
                        cam_ok = false
                      else
                        local app_pt = {x = app_cand.x, y = app_cand.y, z = gz_a}
                        local mid_app = {x = 0.5 * (app_pt.x + pts[1].x), y = 0.5 * (app_pt.y + pts[1].y), z = 0.5 * (app_pt.z + pts[1].z)}
                        local ok_m, _, gz_m = probe_spot_clearance(mid_app, 0.85)
                        -- Low knee-height (0.45m) + waist-height (0.90m) raycast to reject railings, wheelchair ramps, benches & planters!
                        local low_hit1 = vh.raycast({x = app_pt.x, y = app_pt.y, z = app_pt.z + 0.45}, {x = pts[1].x, y = pts[1].y, z = pts[1].z + 0.45}, {options = 7, flags = -1})
                        local low_hit2 = vh.raycast({x = app_pt.x, y = app_pt.y, z = app_pt.z + 0.90}, {x = pts[1].x, y = pts[1].y, z = pts[1].z + 0.90}, {options = 7, flags = -1})
                        local low_hit3 = vh.raycast({x = pts[1].x, y = pts[1].y, z = pts[1].z + 0.45}, {x = pts[2].x, y = pts[2].y, z = pts[2].z + 0.45}, {options = 7, flags = -1})
                        local corridor_blocked = (low_hit1 and low_hit1.pos) or (low_hit2 and low_hit2.pos) or (low_hit3 and low_hit3.pos)
                        if (not ok_m) or (math.abs(gz_m - sc.z) > 0.25) or corridor_blocked or (not has_clear_los(app_pt, pts[1])) then
                          cam_ok = false
                        else
                          if clr_a < min_clr then min_clr = clr_a end
                          local app_h = math.atan(-(pts[1].x - app_pt.x), (pts[1].y - app_pt.y)) % (2.0 * math.pi)
                          approach_out = {x = app_pt.x, y = app_pt.y, z = app_pt.z, heading = app_h}

                          -- Companion start beside approach_start (for 3p walk-and-talk!)
                          local comp_cands = {
                            {x = app_pt.x - ux * 0.35 - cdx * 1.05, y = app_pt.y - uy * 0.35 - cdy * 1.05, z = app_pt.z},
                            {x = app_pt.x - ux * 0.35 + cdx * 1.05, y = app_pt.y - uy * 0.35 + cdy * 1.05, z = app_pt.z},
                            {x = app_pt.x - ux * 1.15,              y = app_pt.y - uy * 1.15,              z = app_pt.z},
                          }
                          for _, cc in ipairs(comp_cands) do
                            local ok_c, _, gz_c = probe_spot_clearance(cc, 0.85)
                            if ok_c and math.abs(gz_c - app_pt.z) <= 0.30 then
                              local cp = {x = cc.x, y = cc.y, z = gz_c}
                              local tgt_cp = (n_actors >= 3) and pts[3] or pts[1]
                              if has_clear_los(cp, tgt_cp) then
                                companion_out = {x = cp.x, y = cp.y, z = cp.z, heading = app_h}
                                break
                              end
                            end
                          end
                          if not companion_out then
                            companion_out = {x = app_pt.x - ux * 0.35 - cdx * 1.00, y = app_pt.y - uy * 0.35 - cdy * 1.00, z = app_pt.z, heading = app_h}
                          end

                          -- Guaranteed obstacle-free departure waypoint along the verified corridor
                          local dep_cand = {x = pts[1].x - ux * math.min(3.2, approach_d * 0.85), y = pts[1].y - uy * math.min(3.2, approach_d * 0.85), z = gz_m}
                          depart_out = {x = dep_cand.x, y = dep_cand.y, z = dep_cand.z}

                          -- Optional walking-approach tracking camera midway along corridor
                          local ca_cand = {
                            x = mid_app.x + cdx * (cam_d * 0.98),
                            y = mid_app.y + cdy * (cam_d * 0.98),
                            z = gz_m + 1.55,
                          }
                          local ch_a1 = vh.raycast({x = mid_app.x, y = mid_app.y, z = gz_m + 1.0}, ca_cand, {options = 7, flags = -1})
                          local ch_a2 = vh.raycast({x = app_pt.x, y = app_pt.y, z = app_pt.z + 1.0}, ca_cand, {options = 7, flags = -1})
                          if not (ch_a1 and ch_a1.pos) and not (ch_a2 and ch_a2.pos) then
                            cam_app_pt = ca_cand
                          end
                        end
                      end
                    end

                    if cam_ok then
                      -- Pick clear alternate 3/4 camera vantage
                      local alt_pt = cam_pt
                      for _, alt_s in ipairs({1.0, -1.0}) do
                        local ac = {
                          x = sc.x + (cdx * 0.76 + ux * 0.65 * alt_s) * cam_d,
                          y = sc.y + (cdy * 0.76 + uy * 0.65 * alt_s) * cam_d,
                          z = sc.z + cam_h + 0.12,
                        }
                        local ch_alt = vh.raycast({x = sc.x, y = sc.y, z = sc.z + 0.95}, ac, {options = 7, flags = -1})
                        if not (ch_alt and ch_alt.pos) then
                          alt_pt = ac
                          break
                        end
                      end

                      -- Compute natural inward/interaction headings for every actor
                      local spots_out = {}
                      for i = 1, n_actors do
                        local ft = sc
                        if layout == "corridor_shop" then
                          if i == 1 then ft = pts[2]
                          elseif i == 2 then ft = pts[1]
                          elseif i == 3 then ft = pts[2]
                          else ft = pts[1] end
                        end
                        local hi = math.atan(-(ft.x - pts[i].x), (ft.y - pts[i].y)) % (2.0 * math.pi)
                        spots_out[i] = {
                          x = pts[i].x,
                          y = pts[i].y,
                          z = pts[i].z,
                          heading = hi,
                        }
                      end

                      if not approach_out then
                        approach_out = {x = spots_out[1].x, y = spots_out[1].y, z = spots_out[1].z, heading = spots_out[1].heading}
                      end
                      local min_clr_r = math.floor(min_clr * 100) / 100
                      found = {
                        layout = layout,
                        num_actors = n_actors,
                        spots = spots_out,
                        approach_start = approach_out,
                        companion_start = companion_out,
                        depart_end = depart_out,
                        stage_center = {x = sc.x, y = sc.y, z = sc.z},
                        cam_anchor = {x = cam_pt.x, y = cam_pt.y, z = cam_pt.z},
                        cam_pos = {cam_pt.x, cam_pt.y, cam_pt.z},
                        cam_pos_alt = {alt_pt.x, alt_pt.y, alt_pt.z},
                        cam_approach_pos = {cam_app_pt.x, cam_app_pt.y, cam_app_pt.z},
                        cam_lookat = {sc.x, sc.y, sc.z + 0.92},
                        min_clearance = min_clr_r,
                        min_clearance_m = min_clr_r,
                        z_diff_m = math.floor((max_z - min_z) * 1000) / 1000,
                      }
                      break
                    end
                  end
                end
              end
            end
          end
          if found then
            reply(msg.cmd_id, true, found)
          else
            reply(msg.cmd_id, false, {error = "no obstacle-free multi-actor stage within 11.5m", layout = layout, num_actors = n_actors})
          end

        elseif cmd == "clear_stage_obstacles" then
          local c = msg.center
          local center = c and {x = c[1], y = c[2], z = c[3]} or (safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x=0,y=0,z=0})
          local rad = msg.radius or 5.5
          local keep = {[tostring(me)] = true}
          for _, a in ipairs(active_actor_list()) do keep[tostring(a.ped)] = true end
          local removed_p, removed_v = 0, 0
          local near_p = vh.nearby("ped", center, rad) or {}
          for _, np in ipairs(near_p) do
            if not keep[tostring(np)] and safe_native("ENTITY::DOES_ENTITY_EXIST", np) then
              -- Move stray ambient ped well out of stage (18m away) so they never clip through actors!
              local pp = safe_native("ENTITY::GET_ENTITY_COORDS", np, true)
              if pp then
                local dx, dy = pp.x - center.x, pp.y - center.y
                local L = math.max(0.1, math.sqrt(dx*dx + dy*dy))
                safe_native("ENTITY::SET_ENTITY_COORDS", np, {x = center.x + (dx/L)*18.0, y = center.y + (dy/L)*18.0, z = pp.z + 0.2}, false, false, false, false, -1.0)
                removed_p = removed_p + 1
              end
            end
          end
          local near_v = vh.nearby("vehicle", center, rad) or {}
          for _, nv in ipairs(near_v) do
            if safe_native("ENTITY::DOES_ENTITY_EXIST", nv) then
              pcall(vh.delete_entity, nv)
              removed_v = removed_v + 1
            end
          end
          wait_frames(5)
          reply(msg.cmd_id, true, {moved_peds = removed_p, removed_vehicles = removed_v})

        elseif cmd == "spawn" then
          local key, mname = nil, nil
          if msg.model and #tostring(msg.model) > 0 then
            key = vh.find_model(msg.model)
            mname = msg.model
          end
          if not key then
            local pat = msg.pattern or "a_f_y_"
            key, mname = find_human_npc_key({pat})
          end
          if not key then
            reply(msg.cmd_id, false, {error = "no ped matching " .. tostring(msg.model or msg.pattern)})
          else
            local me_pos = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x = 0, y = 0, z = 0}
            local at = nil
            local ref_z = me_pos.z
            if msg.world_pos then
              at = {x = msg.world_pos[1], y = msg.world_pos[2], z = msg.world_pos[3]}
              ref_z = at.z
            else
              local off = msg.offset or {0.0, 1.3, 0.0}
              at = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", me, {x = off[1], y = off[2], z = off[3]})
              -- Ground snap with rooftop protection (only raycast from waist height, never +4m balcony/roof!)
              local hit = vh.raycast({x = at.x, y = at.y, z = me_pos.z + 1.2}, {x = at.x, y = at.y, z = me_pos.z - 2.5}, {options = 7, flags = -1})
              if hit and hit.pos and math.abs(hit.pos.z - me_pos.z) <= 1.5 then
                at.z = hit.pos.z + 0.05
              else
                at.z = me_pos.z + 0.05
              end
            end
            local mh = safe_native("ENTITY::GET_ENTITY_HEADING", me) or 0.0
            local nh = mh
            if msg.heading_rad ~= nil then
              nh = msg.heading_rad
            elseif msg.heading_offset_deg then
              nh = (mh + math.rad(msg.heading_offset_deg)) % (2.0 * math.pi)
            elseif msg.face_player ~= false then
              nh = (mh + math.pi) % (2.0 * math.pi)
            end
            local npc = vh.spawn_ped(key, at, nh)
            if npc then
              spawned_peds[#spawned_peds + 1] = npc
              vh.entity_owner(npc, "research_capture")
              -- Keep ped-to-ped collision enabled to prevent body interpenetration!
              safe_native("ENTITY::SET_ENTITY_COLLISION", npc, true, true)
              -- Rooftop-teleport recovery: if wall collision pushed NPC >1.2m above/below ground, reposition to clear spot
              local np0 = safe_native("ENTITY::GET_ENTITY_COORDS", npc, true) or at
              if math.abs(np0.z - ref_z) > 1.2 then
                local fallbacks = {{0.0, 1.15, 0.0}, {0.0, -1.15, 0.0}, {0.45, 0.85, 0.0}, {-0.45, 0.85, 0.0}, {0.0, 0.70, 0.0}}
                for _, fb in ipairs(fallbacks) do
                  local cand = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", me, {x = fb[1], y = fb[2], z = 0.0})
                  if cand then
                    cand.z = me_pos.z + 0.05
                    safe_native("ENTITY::SET_ENTITY_COORDS", npc, cand, false, false, false, false, -1.0)
                    wait_frames(3)
                    local chk = safe_native("ENTITY::GET_ENTITY_COORDS", npc, true)
                    if chk and math.abs(chk.z - me_pos.z) <= 1.0 then break end
                  end
                end
              end
              safe_native("PED::SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", npc, true)
              safe_native("ENTITY::SET_ENTITY_INVINCIBLE", npc, true)
              safe_native("WEAPON::SET_CURRENT_PED_WEAPON", npc, vh.joaat("WEAPON_UNARMED"), true, 0, false, false, 0)
              if msg.face_actor and role_map[msg.face_actor] then
                safe_native("TASK::TASK_TURN_PED_TO_FACE_ENTITY", npc, role_map[msg.face_actor].ped, 1500, 0.0, 0.0, 0.0)
              elseif msg.face_player ~= false and not msg.heading_offset_deg then
                safe_native("TASK::TASK_TURN_PED_TO_FACE_ENTITY", npc, me, 1500, 0.0, 0.0, 0.0)
              end
              local rname = msg.role or ("npc_" .. tostring(next_inst_id))
              role_map[rname] = {ped = npc, role = rname, instance_id = next_inst_id}
              next_inst_id = next_inst_id + 1
              wait_frames(20)
              local np = safe_native("ENTITY::GET_ENTITY_COORDS", npc, true) or at
              reply(msg.cmd_id, true, {role = rname, model = mname, instance_id = role_map[rname].instance_id, pos = {np.x, np.y, np.z}})
            else
              reply(msg.cmd_id, false, {error = "spawn_ped failed"})
            end
          end

        elseif cmd == "object" then
          local mkey = vh.find_model(msg.model or "")
          if not mkey then
            reply(msg.cmd_id, false, {error = "no object model " .. tostring(msg.model)})
          else
            local off = msg.offset or {0.0, 0.8, 0.0}
            local at = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", me, {x = off[1], y = off[2], z = off[3]})
            local obj = vh.spawn_object(mkey, at)
            if obj then
              spawned_objects[#spawned_objects + 1] = obj
              vh.entity_owner(obj, "research_capture")
              local pid = msg.prop_id or ("prop_" .. tostring(#spawned_objects))
              prop_map[pid] = obj
              if msg.attach_actor and role_map[msg.attach_actor] then
                local aped = role_map[msg.attach_actor].ped
                local btag = BONE_TAGS[msg.attach_bone or "SKEL_R_HAND"] or bone_tag(msg.attach_bone or "SKEL_R_HAND")
                local bidx = safe_native("PED::GET_PED_BONE_INDEX", aped, btag) or 0
                local apos = msg.attach_pos or {0.09, 0.02, -0.02}
                local arot = msg.attach_rot or {-75.0, 15.0, 95.0}
                safe_native("ENTITY::ATTACH_ENTITY_TO_ENTITY", obj, aped, bidx,
                  {x = apos[1], y = apos[2], z = apos[3]},
                  {x = arot[1], y = arot[2], z = arot[3]},
                  true, false, false, true, 2)
              end
              wait_frames(10)
              reply(msg.cmd_id, true, {prop_id = pid, model = msg.model, handle = tostring(obj)})
            else
              reply(msg.cmd_id, false, {error = "spawn_object failed"})
            end
          end

        elseif cmd == "transfer_prop" then
          local pid = msg.prop_id or "prop_1"
          local obj = prop_map[pid]
          local target_entry = role_map[msg.to_actor or ""]
          if not (obj and safe_native("ENTITY::DOES_ENTITY_EXIST", obj) and target_entry and safe_native("ENTITY::DOES_ENTITY_EXIST", target_entry.ped)) then
            reply(msg.cmd_id, false, {error = "invalid prop_id or to_actor"})
          else
            safe_native("ENTITY::DETACH_ENTITY", obj, false, false)
            wait_frames(2)
            local tped = target_entry.ped
            local btag = BONE_TAGS[msg.to_bone or "SKEL_R_HAND"] or bone_tag(msg.to_bone or "SKEL_R_HAND")
            local bidx = safe_native("PED::GET_PED_BONE_INDEX", tped, btag) or 0
            local apos = msg.attach_pos or {0.09, 0.02, -0.02}
            local arot = msg.attach_rot or {-75.0, 15.0, 95.0}
            safe_native("ENTITY::ATTACH_ENTITY_TO_ENTITY", obj, tped, bidx,
              {x = apos[1], y = apos[2], z = apos[3]},
              {x = arot[1], y = arot[2], z = arot[3]},
              true, false, false, true, 2)
            wait_frames(4)
            reply(msg.cmd_id, true, {prop_id = pid, to_actor = target_entry.role, to_bone = msg.to_bone or "SKEL_R_HAND"})
          end

        elseif cmd == "detach_prop" then
          local pid = msg.prop_id or "prop_1"
          local obj = prop_map[pid]
          if obj and safe_native("ENTITY::DOES_ENTITY_EXIST", obj) then
            safe_native("ENTITY::DETACH_ENTITY", obj, msg.dynamic == true, msg.collision == true)
            if msg.delete then
              pcall(vh.delete_entity, obj)
              prop_map[pid] = nil
            end
            wait_frames(4)
            reply(msg.cmd_id, true, {prop_id = pid, detached = true})
          else
            reply(msg.cmd_id, false, {error = "unknown prop_id"})
          end

        elseif cmd == "walk_to" then
          local entry = role_map[msg.actor or ""]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          else
            local ped = entry.ped
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", ped, false)
            safe_native("TASK::CLEAR_PED_TASKS", ped, true, false)
            local speed = (msg.speed or 1.15) + 0.0
            local dur = math.floor(msg.duration_ms or 3500)
            local walk_mode = "none"
            local walked_to = nil
            if msg.converse_with and role_map[msg.converse_with] and safe_native("ENTITY::DOES_ENTITY_EXIST", role_map[msg.converse_with].ped) then
              local tped = role_map[msg.converse_with].ped
              local stop_d = (msg.stop_dist or 0.55) + 0.0
              local foff = msg.follow_offset
              if not foff then
                -- Keep companion on whichever lateral side of target_ped they currently occupy (zero crossover!)
                local side_s = 1.0
                local p_me = safe_native("ENTITY::GET_ENTITY_COORDS", ped, true)
                local p_tg = safe_native("ENTITY::GET_ENTITY_COORDS", tped, true)
                local tfwd = safe_native("ENTITY::GET_ENTITY_FORWARD_VECTOR", tped)
                if p_me and p_tg and tfwd then
                  local rdot = (p_me.x - p_tg.x) * tfwd.y + (p_me.y - p_tg.y) * (-tfwd.x)
                  if rdot < 0.0 then side_s = -1.0 end
                end
                foff = {1.05 * side_s, -0.30, 0.0}
              end
              local ok_walk = false
              if msg.use_vi_converse == true then
                -- Exact 13-arg RAGE 9 signature (vEEbbffaffffiE); opt-in since inferred-descriptive
                ok_walk = pcall(vh.native, "TASK::VI_TASK_FOLLOW_AND_CONVERSE_WITH_PED",
                  ped, tped, true, false, speed, stop_d, 0, 0.0, 0.0, 0.0, 0.0, 0, nil)
                if ok_walk then walk_mode = "vi_follow_converse" end
              end
              if not ok_walk then
                -- Corroborated 11-arg RAGE 9 signature (vEEVfifbbbbb): smooth side-by-side companion walk
                ok_walk = pcall(vh.native, "TASK::TASK_FOLLOW_TO_OFFSET_OF_ENTITY",
                  ped, tped, {x = foff[1] + 0.0, y = foff[2] + 0.0, z = foff[3] + 0.0},
                  speed, dur, stop_d, true, false, false, false, false)
                if ok_walk then walk_mode = "follow_offset" end
              end
              if not ok_walk then
                -- Live-verified 5-arg fallback (vEEiff)
                safe_native("TASK::TASK_GO_TO_ENTITY", ped, tped, dur, math.max(stop_d, 1.05), speed)
                walk_mode = "go_to_entity_fallback"
              end
              safe_native("TASK::VI_TASK_LOOK_AT", ped, tped, 0, dur, false, 2, 0)
            elseif msg.world_pos and ((#msg.world_pos >= 3) or (msg.world_pos.x ~= nil and msg.world_pos.y ~= nil)) then
              local wx = msg.world_pos[1] or msg.world_pos.x or 0.0
              local wy = msg.world_pos[2] or msg.world_pos.y or 0.0
              local wz = msg.world_pos[3] or msg.world_pos.z or 0.0
              local dst = {x = wx + 0.0, y = wy + 0.0, z = wz + 0.0}
              -- Ground-snap Z safely with rooftop protection
              local ghit = vh.raycast({x = dst.x, y = dst.y, z = dst.z + 1.5}, {x = dst.x, y = dst.y, z = dst.z - 2.5}, {options = 7, flags = -1})
              if ghit and ghit.pos and math.abs(ghit.pos.z - dst.z) <= 1.6 then
                dst.z = ghit.pos.z + 0.04
              end
              local tgt_h = 0.0
              if msg.heading_rad ~= nil then
                tgt_h = msg.heading_rad + 0.0
              elseif msg.heading ~= nil then
                tgt_h = msg.heading + 0.0
              elseif msg.heading_deg ~= nil then
                tgt_h = math.rad(msg.heading_deg)
              end
              local slide_d = (msg.slide_dist or 0.35) + 0.0
              if msg.use_navmesh == true then
                safe_native("TASK::TASK_GO_TO_COORD_ANY_MEANS", ped, dst, speed, nil, false, 0, -1.0)
                walk_mode = "world_pos_navmesh"
              else
                local ok_go = pcall(vh.native, "TASK::TASK_GO_STRAIGHT_TO_COORD",
                  ped, dst.x, dst.y, dst.z, speed, dur, 0, 0, tgt_h, slide_d, 0)
                if not ok_go then
                  safe_native("TASK::TASK_GO_TO_COORD_ANY_MEANS", ped, dst, speed, nil, false, 0, -1.0)
                  walk_mode = "world_pos_any_means"
                else
                  walk_mode = "world_pos"
                end
              end
              if msg.lookat_actor and role_map[msg.lookat_actor] and safe_native("ENTITY::DOES_ENTITY_EXIST", role_map[msg.lookat_actor].ped) then
                safe_native("TASK::VI_TASK_LOOK_AT", ped, role_map[msg.lookat_actor].ped, 0, dur, false, 2, 0)
              end
              walked_to = {dst.x, dst.y, dst.z}
            elseif msg.target_actor and role_map[msg.target_actor] then
              local tped = role_map[msg.target_actor].ped
              safe_native("TASK::TASK_GO_TO_ENTITY", ped, tped, dur, (msg.stop_dist or 0.95) + 0.0, speed)
              safe_native("TASK::VI_TASK_LOOK_AT", ped, tped, 0, dur, false, 2, 0)
              walk_mode = "target_actor"
            elseif msg.offset then
              local o = msg.offset
              local dst = safe_native("ENTITY::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS", ped, {x = o[1] + 0.0, y = o[2] + 0.0, z = o[3] + 0.0})
              if dst then
                safe_native("TASK::TASK_GO_STRAIGHT_TO_COORD", ped, dst.x, dst.y, dst.z, speed, dur, 0, 0, 0.35, 0.0, 0)
                walk_mode = "offset"
                walked_to = {dst.x, dst.y, dst.z}
              end
            end
            if msg.wait_frames and msg.wait_frames > 0 then
              wait_frames(msg.wait_frames)
            end
            reply(msg.cmd_id, true, {actor = entry.role, walking = true, mode = walk_mode, target_pos = walked_to})
          end

        elseif cmd == "bones" then
          local entry = role_map[msg.actor or "protagonist"]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          elseif msg.clear_all then
            pcall(vh.bone_rotation_clear, entry.ped)
            pcall(vh.bone_transform_clear, entry.ped)
            wait_frames(4)
            reply(msg.cmd_id, true, {cleared = true})
          else
            local done, refused = vh.bones(entry.ped, msg.list or {})
            wait_frames(6)
            reply(msg.cmd_id, done ~= nil, {done = done, refused = refused})
          end

        elseif cmd == "ik_reach" then
          local entry = role_map[msg.actor or ""]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          else
            local ped = entry.ped
            local ik_idx = (msg.arm == "L") and 3 or 4 -- RAGE IK: 3=LeftArm, 4=RightArm
            local tgt_ent = 0
            local tgt_bone = 0
            if msg.target_prop and prop_map[msg.target_prop] and safe_native("ENTITY::DOES_ENTITY_EXIST", prop_map[msg.target_prop]) then
              tgt_ent = prop_map[msg.target_prop]
            elseif msg.target_actor and role_map[msg.target_actor] then
              tgt_ent = role_map[msg.target_actor].ped
              local tb = msg.target_bone or "SKEL_R_HAND"
              tgt_bone = BONE_TAGS[tb] or bone_tag(tb)
            end
            local off = msg.offset or {0.0, 0.0, 0.0}
            local flags = msg.flags or 1
            local blend_in = msg.blend_in_ms or 350
            local blend_out = msg.blend_out_ms or 450
            if tgt_ent ~= 0 then
              safe_native("PED::SET_IK_TARGET", ped, ik_idx, tgt_ent, tgt_bone,
                {x = off[1], y = off[2], z = off[3]}, flags, blend_in, blend_out)
            end
            if msg.wait_frames and msg.wait_frames > 0 then wait_frames(msg.wait_frames) end
            reply(msg.cmd_id, tgt_ent ~= 0, {actor = entry.role, arm = msg.arm or "R", ik_idx = ik_idx})
          end

        elseif cmd == "finger_grasp" then
          local entry = role_map[msg.actor or ""]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          elseif msg.clear then
            pcall(vh.bone_rotation_clear, entry.ped)
            wait_frames(3)
            reply(msg.cmd_id, true, {actor = entry.role, cleared = true})
          else
            local side = (msg.hand == "L" or msg.bone == "SKEL_L_HAND") and "L" or "R"
            local ok_f, done_f = apply_finger_grasp(entry.ped, side, msg.archetype or "cylinder_wrap")
            wait_frames(4)
            reply(msg.cmd_id, ok_f == true, {actor = entry.role, hand = side, archetype = msg.archetype or "cylinder_wrap", done = done_f})
          end

        elseif cmd == "action" then
          local entry = role_map[msg.actor or "protagonist"]
          if not entry or not safe_native("ENTITY::DOES_ENTITY_EXIST", entry.ped) then
            reply(msg.cmd_id, false, {error = "unknown actor"})
          else
            local ok_act = true
            local spawned_prop_name = nil
            if msg.scenario then
              play_scenario(entry.ped, msg.scenario, msg.play_enter)
            elseif msg.dict and msg.clip then
              ok_act = play_clip(entry.ped, msg.dict, msg.clip, msg.loop ~= false)
            elseif msg.combat_target and role_map[msg.combat_target] then
              safe_native("TASK::CLEAR_PED_TASKS", entry.ped, true, false)
              safe_native("PED::SET_BLOCKING_OF_NON_TEMPORARY_EVENTS", entry.ped, false)
              safe_native("TASK::TASK_COMBAT_PED", entry.ped, role_map[msg.combat_target].ped, 0, 16, 0, 0)
            elseif msg.face_actor and role_map[msg.face_actor] then
              safe_native("TASK::TASK_TURN_PED_TO_FACE_ENTITY", entry.ped, role_map[msg.face_actor].ped, 1500, 0.0, 0.0, 0.0)
            end
            if msg.wait_for_prop and msg.scenario then
              -- Wait dynamically until Rockstar's scenario engine spawns & attaches the real native prop into the ped's hand!
              local max_w = msg.max_wait_frames or 150
              local found_o = nil
              for _ = 1, max_w do
                vh.wait(0)
                found_o = find_ped_attached_prop(entry.ped)
                if found_o then break end
              end
              if found_o then
                local mk = vh.model_key(found_o)
                spawned_prop_name = (mk and vh.model_name(mk)) or "scenario_prop"
                -- Let the scenario progress cleanly into peak active hand-object manipulation!
                wait_frames(msg.settle_frames or 32)
              else
                wait_frames(msg.settle_frames or 25)
              end
            elseif msg.wait_frames == nil or msg.wait_frames > 0 then
              wait_frames(msg.wait_frames or 45)
            end
            reply(msg.cmd_id, ok_act, {actor = entry.role, native_prop = spawned_prop_name})
          end

        elseif cmd == "cam" then
          local fov = msg.fov or 45.0
          local roll_deg = msg.roll_deg or 0.0
          local cpos, target
          local cam_type = msg.cam_type or "exo"
          local cam_tag = msg.cam_tag or "exo_cam"
          if msg.mode == "ego" then
            cam_type = "ego"
            local ego_role = msg.actor or "protagonist"
            cam_tag = msg.cam_tag or ("ego_" .. ego_role)
            local entry = role_map[ego_role]
            local eped = entry and entry.ped or me
            local hpos = safe_native("PED::GET_PED_BONE_COORDS", eped, BONE_TAGS["SKEL_HEAD"], {x = 0, y = 0, z = 0})
            if not hpos or (hpos.x == 0 and hpos.y == 0 and hpos.z == 0) then
              local ep = safe_native("ENTITY::GET_ENTITY_COORDS", eped, true) or {x=0,y=0,z=0}
              hpos = {x = ep.x, y = ep.y, z = ep.z + 0.65}
            end
            local eh = safe_native("ENTITY::GET_ENTITY_HEADING", eped) or 0.0
            local fx, fy = -math.sin(eh), math.cos(eh)
            -- Look toward target actor if specified, else straight along actor heading
            local tgt_pt = nil
            if msg.lookat_actor and role_map[msg.lookat_actor] then
              local tped = role_map[msg.lookat_actor].ped
              tgt_pt = safe_native("PED::GET_PED_BONE_COORDS", tped, BONE_TAGS["SKEL_SPINE3"], {x = 0, y = 0, z = 0})
              if not tgt_pt or (tgt_pt.x == 0 and tgt_pt.y == 0) then
                tgt_pt = safe_native("ENTITY::GET_ENTITY_COORDS", tped, true)
              end
            end
            if tgt_pt then
              local dx, dy, dz = tgt_pt.x - hpos.x, tgt_pt.y - hpos.y, tgt_pt.z - hpos.z
              local L = math.max(0.01, math.sqrt(dx*dx + dy*dy + dz*dz))
              fx, fy = dx / L, dy / L
              target = {x = tgt_pt.x, y = tgt_pt.y, z = tgt_pt.z + (msg.z_off or 0.05)}
            else
              target = {x = hpos.x + fx * 3.0, y = hpos.y + fy * 3.0, z = hpos.z + (msg.z_off or -0.15)}
            end
            local fwd = msg.ego_forward or 0.22
            local up = msg.ego_up or 0.04
            cpos = {x = hpos.x + fx * fwd, y = hpos.y + fy * fwd, z = hpos.z + up}
            fov = msg.fov or 78.0
            cur_cam_cfg = {
              pos = cpos, target = target, fov = fov, roll_deg = roll_deg,
              azim_deg = 0, elev_deg = 0, dist_m = 0,
              cam_type = cam_type, cam_tag = cam_tag,
              ego_actor = ego_role, hide_ego_actor = (msg.hide_self == true),
              scene_tag = msg.scene_tag or cur_cam_cfg.scene_tag,
              lighting_tag = msg.lighting_tag or cur_cam_cfg.lighting_tag,
            }
          elseif msg.pos and msg.lookat then
            cpos = {x = msg.pos[1], y = msg.pos[2], z = msg.pos[3]}
            target = {x = msg.lookat[1], y = msg.lookat[2], z = msg.lookat[3]}
            cur_cam_cfg = {
              pos = cpos, target = target, fov = fov, roll_deg = roll_deg,
              azim_deg = 0, elev_deg = 0, dist_m = 0,
              cam_type = cam_type, cam_tag = cam_tag,
              scene_tag = msg.scene_tag or cur_cam_cfg.scene_tag,
              lighting_tag = msg.lighting_tag or cur_cam_cfg.lighting_tag,
            }
          else
            local actors_now = active_actor_list()
            local focal_ped = me
            if msg.focal_actor and role_map[msg.focal_actor] then
              focal_ped = role_map[msg.focal_actor].ped
            elseif hide_protag and #actors_now >= 1 then
              focal_ped = actors_now[1].ped
            end
            local p1 = safe_native("ENTITY::GET_ENTITY_COORDS", focal_ped, true) or {x=0,y=0,z=0}
            local center = p1
            if msg.center == "hand_object" then
              local rh = safe_native("PED::GET_PED_BONE_COORDS", focal_ped, BONE_TAGS["SKEL_R_HAND"], {x = 0, y = 0, z = 0})
              local lh = safe_native("PED::GET_PED_BONE_COORDS", focal_ped, BONE_TAGS["SKEL_L_HAND"], {x = 0, y = 0, z = 0})
              local has_r = rh and (rh.x ~= 0 or rh.y ~= 0)
              local has_l = lh and (lh.x ~= 0 or lh.y ~= 0)
              local hpt = nil
              if msg.hand_bone == "SKEL_L_HAND" and has_l then
                hpt = lh
              elseif msg.hand_bone == "SKEL_R_HAND" and has_r then
                hpt = rh
              else
                hpt = has_r and rh or (has_l and lh or p1)
              end
              -- Auto-pick hand+object pair closest to any spawned/attached/nearby handheld object (works for BOTH native scenario props & explicit props on L/R hands!)
              local cand_objs = {}
              for _, so in ipairs(spawned_objects or {}) do
                if safe_native("ENTITY::DOES_ENTITY_EXIST", so) then cand_objs[#cand_objs + 1] = so end
              end
              local near_o = vh.nearby("object", p1, 1.50) or {}
              for _, oent in ipairs(near_o) do cand_objs[#cand_objs + 1] = oent end
              local hand_cands = {}
              if msg.hand_bone == "SKEL_L_HAND" and has_l then
                hand_cands = {lh}
              elseif msg.hand_bone == "SKEL_R_HAND" and has_r then
                hand_cands = {rh}
              else
                if has_r then hand_cands[#hand_cands + 1] = rh end
                if has_l then hand_cands[#hand_cands + 1] = lh end
              end
              local best_d, best_h, best_op = 0.45, hpt, nil
              local focal_s = tostring(focal_ped)
              for _, hc in ipairs(hand_cands) do
                for _, oent in ipairs(cand_objs) do
                  local op = safe_native("ENTITY::GET_ENTITY_COORDS", oent, true)
                  if op then
                    local d0 = math.sqrt((op.x-hc.x)^2 + (op.y-hc.y)^2 + (op.z-hc.z)^2)
                    local att = safe_native("ENTITY::GET_ENTITY_ATTACHED_TO", oent)
                    local bonus = (att and att ~= 0 and tostring(att) == focal_s) and -0.15 or 0.0
                    if (d0 + bonus) < best_d and d0 < 0.55 then best_d = d0 + bonus; best_h = hc; best_op = op end
                  end
                end
              end
              if best_op then
                center = {x = 0.5*(best_h.x + best_op.x), y = 0.5*(best_h.y + best_op.y), z = 0.5*(best_h.z + best_op.z)}
              else
                center = hpt
              end
            elseif msg.center == "handover_mid" and #actors_now >= 2 then
              local h1 = safe_native("PED::GET_PED_BONE_COORDS", actors_now[1].ped, BONE_TAGS["SKEL_R_HAND"], {x = 0, y = 0, z = 0}) or safe_native("ENTITY::GET_ENTITY_COORDS", actors_now[1].ped, true) or p1
              local h2 = safe_native("PED::GET_PED_BONE_COORDS", actors_now[2].ped, BONE_TAGS["SKEL_R_HAND"], {x = 0, y = 0, z = 0}) or safe_native("ENTITY::GET_ENTITY_COORDS", actors_now[2].ped, true) or p1
              center = {x = 0.5*(h1.x + h2.x), y = 0.5*(h1.y + h2.y), z = 0.5*(h1.z + h2.z)}
            elseif msg.center == "duo" or msg.center == "group" then
              local actors = actors_now
              local kmax = (msg.center == "duo") and math.min(2, #actors) or #actors
              if kmax >= 2 then
                local sx, sy, sz = 0.0, 0.0, 0.0
                for i = 1, kmax do
                  local pi = safe_native("ENTITY::GET_ENTITY_COORDS", actors[i].ped, true) or p1
                  sx, sy, sz = sx + pi.x, sy + pi.y, sz + pi.z
                end
                center = {x = sx / kmax, y = sy / kmax, z = sz / kmax}
              end
            end
            local h = safe_native("ENTITY::GET_ENTITY_HEADING", focal_ped) or 0.0
            local az = msg.azim or 0.0
            local el = msg.elev or 12.0
            local d = msg.dist or 2.6
            local zoff = msg.z_off or 0.10
            local clipped = false
            if msg.avoid_walls ~= false then
              cpos, clipped = safe_orbit_position(center, h, az, el, d, zoff)
            else
              cpos = orbit_position(center, h, az, el, d)
            end
            target = {x = center.x, y = center.y, z = center.z + zoff}
            cur_cam_cfg = {
              pos = cpos, target = target, fov = fov, roll_deg = roll_deg,
              azim_deg = az, elev_deg = el, dist_m = d, clipped = clipped,
              cam_type = cam_type, cam_tag = cam_tag,
              scene_tag = msg.scene_tag or cur_cam_cfg.scene_tag,
              lighting_tag = msg.lighting_tag or cur_cam_cfg.lighting_tag,
            }
          end
          move_rig_cam(cpos, target, fov, roll_deg)
          if msg.near_clip and active_cam then
            safe_native("CAM::SET_CAM_NEAR_CLIP", active_cam, msg.near_clip)
          end
          wait_frames(15)
          reply(msg.cmd_id, true, {pos = {cpos.x, cpos.y, cpos.z}, target = {target.x, target.y, target.z}, fov = fov, cam_type = cam_type, cam_tag = cam_tag})

        elseif cmd == "shoot" then
          local seq_name = msg.seq or "agent_session"
          local prefix = msg.prefix or ("shot_" .. tostring(seq_counter + 1))
          local root = msg.raw_root or RAW_ROOT
          local out_dir = root .. "\\" .. seq_name
          if msg.scene_tag then cur_cam_cfg.scene_tag = msg.scene_tag end
          if msg.lighting_tag then cur_cam_cfg.lighting_tag = msg.lighting_tag end
          local actors = active_actor_list()
          local extra_nearby = {}
          if msg.include_nearby_radius and msg.include_nearby_radius > 0 then
            local seen = {}
            for _, a in ipairs(actors) do seen[tostring(a.ped)] = true end
            if hide_protag and me then seen[tostring(me)] = true end
            local center = cur_cam_cfg.target or safe_native("ENTITY::GET_ENTITY_COORDS", me, true)
            local near = vh.nearby("ped", center, msg.include_nearby_radius) or {}
            local max_n = msg.max_nearby or 4
            local n_added = 0
            for _, np in ipairs(near) do
              if not seen[tostring(np)] and safe_native("ENTITY::DOES_ENTITY_EXIST", np) then
                n_added = n_added + 1
                if n_added <= max_n then
                  local entry = {ped = np, role = "crowd_" .. tostring(n_added), instance_id = 10 + n_added}
                  actors[#actors + 1] = entry
                  extra_nearby[#extra_nearby + 1] = entry
                  safe_native("ENTITY::FREEZE_ENTITY_POSITION", np, true)
                end
              end
            end
          end

          -- Optional: hide ego wearer cleanly during EGO POV capture
          local ego_hidden_ped = nil
          if cur_cam_cfg.hide_ego_actor and cur_cam_cfg.ego_actor and role_map[cur_cam_cfg.ego_actor] then
            ego_hidden_ped = role_map[cur_cam_cfg.ego_actor].ped
            safe_native("ENTITY::SET_ENTITY_VISIBLE", ego_hidden_ped, false)
            wait_frames(6)
          end

          local meta = build_frame_meta(seq_name, msg.label or "agent_shot", cur_cam_cfg, actors)
          local ok_s, ack = trigger_and_wait_capture("full", out_dir, prefix, meta)
          local mask_passes = 0
          if ok_s and msg.masks then
            for _, a in ipairs(actors) do
              if a.ped ~= ego_hidden_ped then
                safe_native("ENTITY::SET_ENTITY_VISIBLE", a.ped, false)
                wait_frames(8)
                trigger_and_wait_capture("mask", out_dir, prefix .. "_hide_id" .. tostring(a.instance_id), nil)
                safe_native("ENTITY::SET_ENTITY_VISIBLE", a.ped, true)
                wait_frames(4)
                mask_passes = mask_passes + 1
              end
            end
          end
          if ego_hidden_ped then
            safe_native("ENTITY::SET_ENTITY_VISIBLE", ego_hidden_ped, true)
            wait_frames(4)
          end
          for _, e in ipairs(extra_nearby) do
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", e.ped, false)
            safe_native("ENTITY::SET_ENTITY_VISIBLE", e.ped, true)
          end
          reply(msg.cmd_id, ok_s, {out_dir = out_dir, prefix = prefix, actors_count = #actors, mask_passes = mask_passes, ack = ack})

        elseif cmd == "shoot_burst" then
          local seq_name = msg.seq or "agent_burst"
          local root = msg.raw_root or RAW_ROOT
          local out_dir = root .. "\\" .. seq_name
          local num_frames = msg.num_frames or 12
          local stride = msg.stride_frames or 4
          if msg.scene_tag then cur_cam_cfg.scene_tag = msg.scene_tag end
          if msg.lighting_tag then cur_cam_cfg.lighting_tag = msg.lighting_tag end
          safe_native("MISC::SET_TIME_SCALE", 1.0)
          for _, a in ipairs(active_actor_list()) do
            safe_native("ENTITY::FREEZE_ENTITY_POSITION", a.ped, false)
          end
          wait_frames(8)
          local actors = active_actor_list()
          local do_track = (msg.track_actor ~= nil and #tostring(msg.track_actor) > 0) or (msg.track_mid == true)
          local track_alpha = (msg.track_smooth or 0.45) + 0.0
          local track_z_off = (msg.track_z_off or 0.05) + 0.0
          local dolly_off = nil
          if do_track and msg.track_dolly == true and cur_cam_cfg and cur_cam_cfg.pos and cur_cam_cfg.target then
            dolly_off = {
              x = cur_cam_cfg.pos.x - cur_cam_cfg.target.x,
              y = cur_cam_cfg.pos.y - cur_cam_cfg.target.y,
              z = cur_cam_cfg.pos.z - cur_cam_cfg.target.z,
            }
          end
          local function get_ped_torso_pt(ped)
            local sp = safe_native("PED::GET_PED_BONE_COORDS", ped, BONE_TAGS["SKEL_SPINE2"], {x = 0, y = 0, z = 0})
            if sp and (math.abs(sp.x) > 0.05 or math.abs(sp.y) > 0.05) then
              return {x = sp.x, y = sp.y, z = sp.z + track_z_off}
            end
            local ep = safe_native("ENTITY::GET_ENTITY_COORDS", ped, true)
            if ep then return {x = ep.x, y = ep.y, z = ep.z + 0.90 + track_z_off} end
            return nil
          end
          local captured = 0
          for fi = 1, num_frames do
            local re_aimed = false
            if do_track and cur_cam_cfg and cur_cam_cfg.pos then
              local live_tgt = nil
              if msg.track_actor and role_map[msg.track_actor] and safe_native("ENTITY::DOES_ENTITY_EXIST", role_map[msg.track_actor].ped) then
                live_tgt = get_ped_torso_pt(role_map[msg.track_actor].ped)
              elseif msg.track_mid == true then
                local sx, sy, sz, cnt = 0.0, 0.0, 0.0, 0
                local role_filter = nil
                if type(msg.track_roles) == "table" and #msg.track_roles > 0 then
                  role_filter = {}
                  for _, rn in ipairs(msg.track_roles) do role_filter[rn] = true end
                end
                for _, a in ipairs(actors) do
                  if (not role_filter or role_filter[a.role]) and safe_native("ENTITY::DOES_ENTITY_EXIST", a.ped) then
                    local tp = get_ped_torso_pt(a.ped)
                    if tp then
                      sx, sy, sz, cnt = sx + tp.x, sy + tp.y, sz + tp.z, cnt + 1
                    end
                  end
                end
                if cnt > 0 then
                  live_tgt = {x = sx / cnt, y = sy / cnt, z = sz / cnt}
                end
              end
              if live_tgt then
                local prev = cur_cam_cfg.target or live_tgt
                local a_ema = (fi == 1) and 1.0 or track_alpha
                local sm_tgt = {
                  x = prev.x + (live_tgt.x - prev.x) * a_ema,
                  y = prev.y + (live_tgt.y - prev.y) * a_ema,
                  z = prev.z + (live_tgt.z - prev.z) * a_ema,
                }
                local cam_p = cur_cam_cfg.pos
                if dolly_off then
                  local cand_p = {x = sm_tgt.x + dolly_off.x, y = sm_tgt.y + dolly_off.y, z = sm_tgt.z + dolly_off.z}
                  local dhit = vh.raycast(sm_tgt, cand_p, {options = 7, flags = -1})
                  if not (dhit and dhit.pos) then
                    cam_p = cand_p
                    cur_cam_cfg.pos = cam_p
                  end
                end
                cur_cam_cfg.target = sm_tgt
                move_rig_cam(cam_p, sm_tgt, cur_cam_cfg.fov or 45.0, cur_cam_cfg.roll_deg or 0.0)
                -- Wait 1 frame so GPU world_to_view & GET_FINAL_RENDERED_CAM_* match the updated aim sub-pixel cleanly
                wait_frames(1)
                re_aimed = true
              end
            end
            -- Self-heal script camera if game idle/intro camera ever attempted to take over!
            if (not re_aimed) and cur_cam_cfg and cur_cam_cfg.pos and cur_cam_cfg.target then
              local cam_ok = active_cam and safe_native("CAM::DOES_CAM_EXIST", active_cam) and safe_native("CAM::IS_CAM_RENDERING", active_cam)
              if not cam_ok then
                move_rig_cam(cur_cam_cfg.pos, cur_cam_cfg.target, cur_cam_cfg.fov or 45.0, cur_cam_cfg.roll_deg or 0.0)
                wait_frames(4)
              end
            end
            local prefix = string.format("%s_f%03d", msg.prefix or "b", fi)
            local meta = build_frame_meta(seq_name, msg.label or "dynamic_burst", cur_cam_cfg, actors)
            local ok_s, _ = trigger_and_wait_capture("full", out_dir, prefix, meta)
            if ok_s then captured = captured + 1 end
            local rem_stride = re_aimed and math.max(1, stride - 1) or stride
            wait_frames(rem_stride)
          end
          reply(msg.cmd_id, captured > 0, {out_dir = out_dir, captured = captured, num_frames = num_frames, tracked = do_track})

        elseif cmd == "shoot_cubemap" then
          local cname = msg.name or "hdri_01"
          local root = msg.raw_root or RAW_ROOT
          local out_dir = root .. "\\hdris\\" .. cname
          local basep = safe_native("ENTITY::GET_ENTITY_COORDS", me, true) or {x=0,y=0,z=0}
          local cpos = {x = basep.x, y = basep.y, z = basep.z + (msg.height or 1.45)}
          -- Hide protagonist & all nearby peds cleanly so environment HDRI has zero floating actors
          local hidden = {me}
          local near = vh.nearby("ped", basep, 35.0) or {}
          for _, np in ipairs(near) do hidden[#hidden + 1] = np end
          for _, hp in ipairs(hidden) do
            safe_native("ENTITY::SET_ENTITY_VISIBLE", hp, false)
          end
          safe_native("MISC::SET_TIME_SCALE", 0.0)
          wait_frames(10)

          -- 6 exact 90-deg vertical-FOV cube faces (central 1080x1080 is exact 90x90 deg; stitching uses exact GPU world_to_view!)
          local faces = {
            {name = "face_ny", pitch =   0.0, yaw =   0.0},
            {name = "face_px", pitch =   0.0, yaw = -90.0},
            {name = "face_py", pitch =   0.0, yaw = 180.0},
            {name = "face_nx", pitch =   0.0, yaw =  90.0},
            {name = "face_pz", pitch =  89.5, yaw =   0.0},
            {name = "face_nz", pitch = -89.5, yaw =   0.0},
          }
          local ok_cnt = 0
          for _, f in ipairs(faces) do
            set_rig_cam_euler(cpos, f.pitch, 0.0, f.yaw, 90.0)
            wait_frames(18)
            local meta = {sequence = "hdri_" .. cname, face = f.name, pos = {cpos.x, cpos.y, cpos.z}, pitch = f.pitch, yaw = f.yaw, fov = 90.0}
            local ok_s, _ = trigger_and_wait_capture("full", out_dir, f.name, meta)
            if ok_s then ok_cnt = ok_cnt + 1 end
          end

          safe_native("MISC::SET_TIME_SCALE", 1.0)
          for _, hp in ipairs(hidden) do
            if safe_native("ENTITY::DOES_ENTITY_EXIST", hp) then
              safe_native("ENTITY::SET_ENTITY_VISIBLE", hp, true)
            end
          end
          wait_frames(6)
          reply(msg.cmd_id, ok_cnt == 6, {out_dir = out_dir, faces_captured = ok_cnt})

        elseif cmd == "teardown" then
          cleanup_all()
          reply(msg.cmd_id, true, {status = "torn_down"})
          vh.write_file("session_status.txt", "done|" .. tostring(seq_counter) .. "\n")
          return

        else
          reply(msg.cmd_id, false, {error = "unknown cmd: " .. tostring(cmd)})
        end
      end
    end
  end
end

-- Auto-start either Interactive Agent Director Mode (when agent_mode.txt exists) or Automated Batch Capture
vh.after(1000, function()
  local is_agent = vh.read_file("agent_mode.txt") ~= nil
  local entry = is_agent and run_agent_director_loop or run_capture_session
  local ok, err = pcall(entry)
  if not ok then
    log("FATAL LUA ERROR: " .. tostring(err))
    pcall(cleanup_all)
    pcall(vh.write_file, "session_status.txt", "error|" .. tostring(err) .. "\n")
  end
end)
