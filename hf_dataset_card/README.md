---
license: cc-by-nc-4.0
language:
- en
pretty_name: "Leonida-4D v3.0 (Multi-Config 3D Kinematics, Macro HOI & SAPIEN PhysX Benchmark)"
size_categories:
- 10K<n<100K
task_categories:
- robotics
- image-segmentation
- depth-estimation
tags:
- multi-view
- egocentric
- exocentric
- human-object-interaction
- dexterous-manipulation
- contact-physics
- 3d-pose
- hand-pose
- smplx
- mano
- sapien
- physx
- sim2real
- parquet
- croissant
- zero-game-pixels
- safe-everyday-hoi
configs:
- config_name: sapien_physx_grasp_benchmark
  default: true
  data_files:
  - split: train
    path: data/sapien_physx_grasp_benchmark/train-*.parquet
- config_name: long_horizon_4d_kinematics
  data_files:
  - split: train
    path: data/long_horizon_4d_kinematics/train-*.parquet
- config_name: multiview_dome_geometry
  data_files:
  - split: train
    path: data/multiview_dome_geometry/train-*.parquet
- config_name: macro_hand_object_3d
  data_files:
  - split: train
    path: data/macro_hand_object_3d/train-*.parquet
- config_name: benchmarks_eval_splits
  data_files:
  - split: train
    path: data/benchmarks_eval_splits/train-*.parquet
- config_name: smplx_clean
  data_files:
  - split: train
    path: data/smplx_clean/train-*.parquet
---

# Dataset Card for Leonida-4D v3.0 (`MLGDT/Leonida-4D-SMPLX`)

[![Interactive Space](https://img.shields.io/badge/🤗%20Space-Leonida--4D--Explorer-blue.svg)](https://huggingface.co/spaces/MLGDT/Leonida-4D-Explorer)
[![Project Website](https://img.shields.io/badge/Website-GitHub%20Pages-0969da.svg)](https://steve-strange.github.io/Leonida-4D/)
[![Open-Source Code](https://img.shields.io/badge/GitHub-Steve--Strange%2FLeonida--4D-24292e.svg)](https://github.com/Steve-Strange/Leonida-4D)
[![MLCroissant 1.0](https://img.shields.io/badge/Schema-MLCroissant%201.0-f59e0b.svg)](croissant.json)
[![Safety](https://img.shields.io/badge/Safety-Zero%20Game%20Pixels%20%7C%20Safe%20Everyday%20HOI-10b981.svg)](DATA_LICENSE.md)

<p align="center">
  <img src="assets/figures/fig_v4_sapien_grasp_stability_audit.png" alt="Leonida-4D SAPIEN 3.0.3 PhysX 240Hz Grasp Stability Audit (216 Rollouts)" width="100%" />
</p>
<p align="center">
  <em><strong>Top:</strong> 216-rollout SAPIEN 3.0.3 PhysX 240Hz grasp stability audit across 6 everyday watertight parametric CAD objects (100% open-source Vulkan RT + Blender AgX renders). Stage-C Exact-SDF optimization drives max penetration <code>13.0 &rarr; 0.000 mm</code> and lifts PhysX pass rate to <code>87.5%</code> (<code>91.7%</code> gravity hold).</em>
</p>

<p align="center">
  <img src="assets/figures/fig_exp5_obb_vs_mesh_contact.png" alt="Exp 5: Controlled 2x2 Causal Ablation (OBB vs Watertight Mesh x Raw IK vs Stage-C Exact-SDF)" width="100%" />
</p>
<p align="center">
  <em><strong>Bottom:</strong> Exp 5 controlled 2&times;2 causal ablation on 288 unseen-object &times; unseen-HDRI views — watertight geometry + Stage-C Exact-SDF yields <code>2.99&times;</code> 3D AUPRC (<code>0.1659 &rarr; 0.4964</code>), <code>&minus;91.1 pp</code> penetration false-contact elimination (<code>100.0% &rarr; 8.86%</code>), and <code>12.6&times;</code> lower fingertip MAE (<code>7.06 &rarr; 0.56 mm</code>).</em>
</p>

---

## Dataset Summary

**`MLGDT/Leonida-4D-SMPLX` (v3.0)** is the **100% copyright-free, zero-game-pixel, safety-filtered public Track B release** of **Leonida-4D**: a synchronized multi-agent Egocentric (`EGO`) + Exocentric (`EXO`) 4D Human-Object Interaction (HOI), calibrated 3D geometry, and fine-grained contact physics benchmark bridged to open-source **SMPL-X / MANO + SAPIEN 3.0.3 PhysX + Blender 4.5 AgX**.

- **Full Local Capture Scale**: `19,768` safe everyday frames across multi-stage long-horizon episodes, synchronized `2×EGO + 8×EXO` domes, and 16-view `<0.28 mm/px` macro scans.
- **Public Track B Parquet Scale (This Repo)**: **`17,117` pure-3D calibrated frames & physics rows** across **5 PyArrow Parquet configs** + backwards-compatible `smplx_clean` (`113` rows; `17,230` total rows) + **`croissant.json` (MLCroissant 1.0)** + **11 watertight parametric CAD `.obj` meshes** + open-source SAPIEN Vulkan RT renders & comparison MP4 (`assets/videos/sapien_physx_grasp_stability_216rollouts.mp4`).
- **Interactive 3D & Physics Browser**: Explore calibrated camera frustums, 58-joint + 30-finger 3D skeletons, 6-DoF tight OBBs, and the 216-rollout SAPIEN PhysX comparator live in **[`MLGDT/Leonida-4D-Explorer`](https://huggingface.co/spaces/MLGDT/Leonida-4D-Explorer)**.

---

## Dataset Configurations (Multi-Config Parquet + Backwards-Compatible `smplx_clean`)

| Config Name | Format | Rows | Coverage & Contents |
| --- | --- | ---: | --- |
| **`sapien_physx_grasp_benchmark`** *(default)* | Parquet + Inline `Image()` | **256** *(656 rollouts)* | **216** individual v4 SAPIEN 3.0.3 PhysX 240Hz rollouts (`6` everyday CAD objects × `3` conditions × `3` stress tests × `4` `(m, μ)` regimes) + **40** counterfactual gravity regime summaries (`440` rollouts) = **`656` PhysX rollouts**, with native inline SAPIEN Vulkan RT renders & 3D Exact-SDF contact heatmaps. |
| **`long_horizon_4d_kinematics`** | Parquet | **12,366** | **`119 / 121` QA-passed** 4-stage pure-native long-horizon everyday HOI episodes (`clipping_qa.json` `qa_pass == True`; 2 clipping failures strictly excluded). Per-frame `K, R, t`, exact median bone `reproj_err_px`, 58-joint full-body + 30 bilateral finger 3D skeletons, 6-DoF tight OBBs, and 4-stage atomic task timelines. |
| **`multiview_dome_geometry`** | Parquet | **1,341** | **`120`** pure-native `v4mv` 10-cam (`2×EGO + 8×EXO`) domes (`1,200f`) + **`7`** clean `v3` everyday workshop/gym domes (`67f`) + **`7`** clean `bm01..06, bm08` benchmark domes (`74f`, `bm04/bm05` held-out cross-lighting). |
| **`macro_hand_object_3d`** | Parquet | **3,088** | **`120`** pure-native `v4mac` 16-view `<0.28 mm/px` dual-ring macro scans (`1,920f`) + **`3`** clean `v3mac` (`48f`) + **`70`** clean `mac_*` (`1,120f`) with turntable azimuth/elevation, `mm_per_px`, 58-joint skeletons, 6-DoF OBBs, and millimeter hand-object distances. |
| **`benchmarks_eval_splits`** | Parquet | **66** | Verified quantitative results across **Exp 1–5**, Stage-C 216-rollout aggregates, and official dataset split definitions. |
| **`smplx_clean`** *(legacy compat)* | Parquet + Assets | **113** | Sanitized v1 Track B manifest (`annotations_3d_only`, 58-joint `.npz` trajectories, `episodes_3d_intent`, canonical everyday object `.ply` assets) kept for 100% backwards compatibility. |

### Downloadable Open-Source Assets (`assets/`)
- **`assets/cad_meshes/`**: 11 watertight parametric everyday CAD `.obj` meshes (`cordless_drill`, `claw_hammer`, `spray_bottle`, `coffee_mug`, `smartphone`, `rfid_scanner`, `slim_smartphone`, `thick_actioncam`, `soda_can`, `wide_tablet`, `compact_tool`).
- **`assets/videos/sapien_physx_grasp_stability_216rollouts.mp4`**: 100% open-source SAPIEN 3.0.3 Vulkan RT + Blender 4.5 AgX side-by-side grasp stability comparison reel.
- **`assets/figures/`**: Publication-grade benchmark and physics audit figures (`fig_v4_sapien_grasp_stability_audit.png`, `fig_exp5_obb_vs_mesh_contact.png`, `fig_sapien_counterfactual_gravity.png`, `exp1_sim2real_seg_summary.png`, `exp3_multiview_geom_summary.png`, `bm06_retarget_preview_grid.png`).
- **`assets/sapien_renders/`**: Per-object SAPIEN Vulkan RT + AgX keyframes and 3D Exact-SDF contact heatmaps.

---

## Verified Highlights & Benchmarks (Exp 1–5 & 656-Rollout PhysX)

| Verification Suite | Core Verified Result |
| --- | --- |
| **V4 Grasp Stability Audit** *(216 PhysX 240Hz Rollouts)* | Stage-C Exact-SDF reduces MaxPen **`12.976 / 11.654 → 0.000 mm`**, PenVol **`6.74 / 10.43 → 0.000 cm³`**, Fingertip Gap **`63.60 / 33.98 → 2.31 mm`**, boosts Ferrari-Canny $\varepsilon$ **`0.0000 / 0.0051 → 0.0676`**, and lifts PhysX pass rate to **`87.5%`** (`91.7%` Gravity Hold, `87.5%` 0.60 N·s Lateral Shake, `83.3%` 90° Tilt). |
| **Counterfactual CAD Gravity** *(440 PhysX 240Hz Rollouts)* | Across 5 watertight CAD geometries (2 unseen: Soda Can, Compact Tool), Stage-C slashes gravity drop rate **`8.9×`** (`81.4% → 9.1%`, reaching `0.0%` drop on Thick Action-Cam & unseen Soda Can) and cuts 1.0 s CoM drift **`494×`** (`2426.9 → 4.91 mm`). |
| **Exp 1 · Sim2Real Segmentation** *(Real CORE4D 120f + OOD 21f)* | `mixed_20` beats `real_only_20` on real CORE4D (`0.8671` vs `0.8657` PIoU) while curing outdoor OOD forgetting (**`+17.72 pp`**; Neon Night **`0.607 → 0.910`, `+30.3 pp`**). |
| **Exp 2 · Dense 3D Geometry** *(Depth + Normals + Mask)* | Quantifies EGO FoV scale shift (`5.2×` $\delta_1$ recovery `0.095 → 0.491` under median scaling); Multi-Task Mask synergy boosts unseen cross-scene `bm08` metric $\delta_1$ by **`+8.3 pp`**. |
| **Exp 3 · Multi-View 3D Geometry** *(13 Rigs, 170 Pairs)* | `1view → 8view` cuts 3D MPJPE **`67.36 → 6.36 mm`** (`100%` PCK@5cm); `8+EGO` achieves **`100%`** coverage & occlusion recovery; SE(3) FiLM cuts unseen cross-view 3D error **`−301.0 mm (−19.3%)`**. |
| **Exp 4 · Hand Model Stress Test** *(SAM3 FT-1219, 144f)* | **`0.8891 IoU / 0.9413 Dice / 0.9790 Prec`** on close-ups & **`0.0%` (`0/15`)** absent-hand FP while surfacing `−22.1 pp` L/R asymmetry (`R 0.5004` vs `L 0.2799`) and multi-person 2-slot collapse. |
| **Exp 5 · 2×2 Causal Contact Ablation** *(288 Unseen Views)* | Watertight Mesh + Stage-C Exact-SDF + CF-CAD lifts 3D AUPRC **`2.99×`** (`0.1659 → 0.4964`), 2D IoU **`1.71×`** (`0.1891 → 0.3234`), cuts Tip MAE **`12.6×`** (`7.06 → 0.56 mm`), and slashes penetration false-contact **`−91.1 pp`** (`100.0% → 8.86%`). |

---

## Quickstart (`datasets.load_dataset`)

### 1. SAPIEN PhysX Grasp Stability Benchmark (Default Config with Native Inline Images)
```python
from datasets import load_dataset

ds = load_dataset("MLGDT/Leonida-4D-SMPLX", "sapien_physx_grasp_benchmark", split="train")
sample = ds[0]
print(sample["object_display_name"], sample["condition"], sample["max_pen_mm"], sample["pass_rate_pct"])
sample["preview_image"].save("sapien_grasp_preview.png")
sample["sdf_heatmap_image"].save("sapien_sdf_heatmap.png")
```

### 2. Long-Horizon 4D Kinematics (119 QA-Passed 4-Stage Everyday HOI Episodes)
```python
import json
from datasets import load_dataset

ds = load_dataset("MLGDT/Leonida-4D-SMPLX", "long_horizon_4d_kinematics", split="train")
row = ds[0]
K = json.loads(row["camera_K_json"])
skeletons = json.loads(row["skeletons_58joint_3d_json"])  # 58-joint full body + 30 fingers
obbs = json.loads(row["objects_6dof_obb_json"])           # 6-DoF tight everyday OBBs
print(row["episode_id"], row["stage_label"], f"reproj={row['reproj_err_px']:.3f}px")
```

### 3. Multi-View `2×EGO + 8×EXO` Domes & 16-View `<0.28 mm/px` Macro Scans
```python
from datasets import load_dataset

domes = load_dataset("MLGDT/Leonida-4D-SMPLX", "multiview_dome_geometry", split="train")
macros = load_dataset("MLGDT/Leonida-4D-SMPLX", "macro_hand_object_3d", split="train")
bench = load_dataset("MLGDT/Leonida-4D-SMPLX", "benchmarks_eval_splits", split="train")
legacy = load_dataset("MLGDT/Leonida-4D-SMPLX", "smplx_clean", split="train")  # backwards-compatible
```

---

## Strict Content-Safety & IP Compliance Policy

- **Zero Weapons / Zero Violence (`safe_everyday_hoi` Only)**: All simulator actions involving firearms, reloading, or interpersonal violence are strictly excluded from all training splits, excluded from robotic retargeting, and **100% excluded** from every Parquet split, JSON, mesh, and image in this public repository.
- **Zero Proprietary Game Pixels or Assets**: This public Track B release contains **zero raw game screenshots, zero G-buffer image frames, zero game textures, zero game binaries, and zero extracted proprietary game meshes**. All visual media are 100% open-source **SAPIEN 3.0.3 Vulkan RT + Blender 4.5 AgX** renders, parametric watertight CAD meshes, or quantitative Matplotlib charts.

---

## License & Citation

Code is released under **Apache 2.0** (`LICENSE`). Derived 3D numeric geometry, kinematic trajectories, parametric CAD assets, and open-source SAPIEN/SMPL-X renders are released strictly for **non-commercial academic research** under **CC BY-NC 4.0** (`DATA_LICENSE.md`).

```bibtex
@article{leonida4d2027,
  title   = {Leonida-4D: Synchronized Multi-Agent Egocentric-Exocentric 4D Human-Object Interaction and Dense Geometry from Modern Ray-Traced Worlds},
  author  = {Anonymous Authors},
  journal = {arXiv preprint},
  year    = {2027}
}
```
