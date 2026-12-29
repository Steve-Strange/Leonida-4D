# Leonida-4D (v4.1): Synchronized Multi-Agent Ego-Exo 4D Human-Object Interaction, Pure-Native Long-Horizon Tasks, Zero-Penetration Exact-SDF Contact & SAPIEN PhysX Bridge

[![Release](https://img.shields.io/badge/Release-v4.1.0-1d4ed8.svg)](https://github.com/Steve-Strange/Leonida-4D/releases/tag/v4.1.0)
[![Paper](https://img.shields.io/badge/Paper-PDF%20%26%20LaTeX-b31b1b.svg)](paper/Leonida-4D.pdf)
[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-0969da.svg)](https://steve-strange.github.io/Leonida-4D/)
[![Dataset](https://img.shields.io/badge/HuggingFace-MLGDT%2FLeonida--4D--SMPLX%20(v3.0%20Parquet)-ffd21e.svg)](https://huggingface.co/datasets/MLGDT/Leonida-4D-SMPLX)
[![HF Space](https://img.shields.io/badge/HF%20Space-Leonida--4D--Explorer-6d28d9.svg)](https://huggingface.co/spaces/MLGDT/Leonida-4D-Explorer)
[![License](https://img.shields.io/badge/Code%20License-Apache--2.0-059669.svg)](LICENSE)
[![Safety](https://img.shields.io/badge/Safety-Zero%20Weapons%20%7C%20Safe%20Everyday%20HOI-2ea44f.svg)](DATA_LICENSE.md)

<p align="center">
  <img src="docs/assets/fig_v4_sapien_grasp_stability_audit.png" alt="Leonida-4D v4.1 SAPIEN 3.0.3 PhysX 240Hz 216-Rollout Grasp Stability and Zero-Penetration Audit across 6 watertight everyday CAD objects" width="100%"/>
  <br/>
  <em><strong>100% Open-Source SAPIEN 3.0.3 Vulkan RT + PhysX 240 Hz Verification (Zero Game Pixels, Zero Weapons):</strong> 216-rollout grasp stability &amp; zero-penetration audit across 6 watertight everyday CAD objects &times; 3 conditions &times; 3 physical stress tests &times; 4 (m, &mu;) regimes. <code>Native+Stage-C</code> eliminates penetration to <strong>0.000 mm / 0.0000 cm&sup3;</strong> on all 6 objects with <strong>87.5%</strong> pass rate (<strong>0.0%</strong> drop on Spray Bottle, Coffee Cup, Smartphone &amp; RFID Scanner) vs <strong>100.0%</strong> drop for <code>Static-Pen FAIL</code>.</em>
</p>

**Leonida-4D** is an open-source multi-modal 4D capture architecture, fine-grained hand-object contact physics framework, cross-engine **SMPL-X/MANO + SAPIEN 3.0.3 / Blender 4.5** bridge, and five-pillar generalization benchmark suite designed to overcome the **"Sterile Studio Trap"** of indoor laboratory HOI datasets (*ContactPose*, *GRAB*, *DexYCB*, *ARCTIC*, *OakInk2*, *CORE4D*, *GigaHands*) while providing pixel-locked calibrated 3D geometry, watertight CAD contact physics, and dynamic PhysX verification missing from existing outdoor/synthetic benchmarks.

> **Strict Content-Safety & IP Compliance Policy**: All simulator actions involving weapons, firearms, reloading, or interpersonal violence are permanently tagged `restricted_combat_weapon`, strictly excluded from all training splits, excluded from robotic retargeting, and **100% excluded from all public releases** (GitHub, Project Page, HuggingFace Dataset & Space). Public Track B releases contain **`safe_everyday_hoi`** interactions only and **zero proprietary game pixels, binaries, meshes, or textures**.

---

## What's New in v4.1

### 1. Scaled Safe Everyday Multi-Modal Corpus (`19,768` Frames across `609` Sequences)
- **Pure-Native 4-Stage Long-Horizon Tasks (`v4lh`)**: **`119 / 121` QA-passed** 104-frame continuous multi-stage everyday episodes (**`12,574` frames**, **`98.3%`** QA pass rate, **`110 / 121`** strict **`0.0%`** 360° anti-clipping wall-clip) spanning 10 workflow templates (warehouse logistics, café service, auto workshop, commercial cleaning, landscaping, field survey, outdoor kitchen, photography production, gym hydration, metalwork dispatch) across 7 lighting/weather regimes.
- **Synchronized 10-Camera Multi-View Domes (`v4mv`)**: **`120`** calibrated pure-native multi-view domes (`2×EGO + 8×EXO`) capturing pixel-locked 14-modality observations (`0.26–1.38 px` reprojection error).
- **Sub-Millimeter 16-View Macro Scans (`v4mac`)**: **`120`** dual-ring 16-view `<0.28 mm/px` hand-object close-up turntable scans resolving per-phalanx contact geometry.
- **360° Linear Float32 HDRI Library**: **`55`** seamless equirectangular float32 `.hdr` environment domes ready for SAPIEN 3.0.3 Vulkan RT and Blender 4.5 AgX OCIO relighting (`0.00023 px` cross-engine camera drift).

### 2. 216-Rollout SAPIEN 3.0.3 PhysX 240 Hz Grasp Stability & Zero-Penetration Audit (`656` Total PhysX Rollouts)
Combined with the `440` counterfactual free-dynamics gravity rollouts, Leonida-4D v4.1 delivers **`656` real SAPIEN 3.0.3 PhysX 240 Hz rollouts**. In the v4.1 stability audit (`bridge_handrender/sapien_v4_grasp_stability_auditor.py`), **6 watertight everyday CAD objects** × **3 grasp conditions** (`Static-Pen FAIL`, `Native-Raw`, `Native+Stage-C PASS`) × **3 physical stress tests** (`Gravity Hold −9.81 m/s²`, `Lateral Shake 0.6 N·s`, `90° Wrist Tilt`) × **4 `(m, μ)` regimes** (`m ∈ {0.18, 0.36} kg`, `μ ∈ {0.6, 0.9}`, `1.2 s` per rollout) prove that exact-SDF refinement eliminates interpenetration while achieving genuine force-closure stability:

| Everyday Watertight CAD Object | Max Pen. (mm) ↓ (`FAIL → Raw → Stage-C`) | Pen. Vol. (cm³) ↓ (`FAIL → Stage-C`) | Tip Gap (mm) ↓ (`Stage-C`) | Active Fingers ↑ (`Stage-C`) | Ferrari-Canny `ε` ↑ (`FAIL → Stage-C`) | Drop Rate (%) ↓ (`FAIL → Raw → Stage-C`) | Med CoM Drift @ 1.2s (mm) ↓ (`FAIL → Stage-C`) |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| **Cordless Drill** (`7.2×27.2×27.6 cm`) | `10.363 → 8.807 → 0.000` | `10.0052 → 0.0000` | `2.16` | `4.80 / 5` | `0.0000 → 0.0505` | `100.0% → 0.0% → 16.7%` | `7,408.6 → 11.65` |
| **Claw Hammer** (`13.0×5.0×33.4 cm`) | `9.457 → 18.392 → 0.000` | `0.8356 → 0.0000` | `3.26` | `5.00 / 5` | `0.0000 → 0.0451` | `100.0% → 0.0% → 58.3%` | `7,002.9 → 52.99` |
| **Spray Bottle** (`11.2×8.8×31.2 cm`) | `17.248 → 12.962 → 0.000` | `8.4483 → 0.0000` | `1.39` | `5.00 / 5` | `0.0000 → 0.0161` | `100.0% → 16.7% → 0.0%` | `7,206.5 → 28.38` |
| **Coffee Cup / Mug** (`10.8×7.8×12.3 cm`) | `18.665 → 7.681 → 0.000` | `13.7028 → 0.0000` | `2.26` | `5.00 / 5` | `0.0000 → 0.2007` | `100.0% → 0.0% → 0.0%` | `7,202.9 → 6.94` |
| **Smartphone** (`7.9×1.2×16.5 cm`) | `5.750 → 5.377 → 0.000` | `2.4827 → 0.0000` | `2.23` | `4.90 / 5` | `0.0000 → 0.0392` | `100.0% → 100.0% → 0.0%` | `68.2 → 3.42` |
| **RFID Barcode Scanner** (`11.9×9.0×22.1 cm`) | `16.371 → 16.707 → 0.000` | `4.9812 → 0.0000` | `2.56` | `4.60 / 5` | `0.0000 → 0.0539` | `100.0% → 0.0% → 0.0%` | `6,992.5 → 4.01` |
| **6-Object Aggregate (`216` Rollouts)** | **`12.976 → 11.654 → 0.000`** | **`6.7426 → 0.0000`** | **`2.31`** | **`4.88 / 5`** | **`0.0000 → 0.0676`** | **`100.0% → 19.4% → 12.5%` (`87.5%` pass)** | **`7,102.9 → 9.29`** |

- **Per-Stress-Test Pass Rate (`Native+Stage-C` vs `Static-Pen FAIL`)**: Gravity Hold (`-9.81 m/s²`): **`91.7%` pass** (`8.3%` drop, `7.99 mm` drift) vs `0.0%` · Lateral Shake (`0.6 N·s`): **`87.5%` pass** (`12.5%` drop, `8.97 mm` drift) vs `0.0%` · 90° Wrist Tilt: **`83.3%` pass** (`16.7%` drop, `12.06 mm` drift) vs `0.0%`.
- **Interactive Video & Project Page**: Watch the full side-by-side 6-object SAPIEN 3.0.3 PhysX 240 Hz comparison video live at [https://steve-strange.github.io/Leonida-4D/#v41-audit](https://steve-strange.github.io/Leonida-4D/#v41-audit) or explore interactively in [HuggingFace Space (`MLGDT/Leonida-4D-Explorer`)](https://huggingface.co/spaces/MLGDT/Leonida-4D-Explorer).

---

## Core Technical Pillars

1. **Non-Invasive 14-Modality Engine Interception & Macro Scanning (`capture/` & `extraction/`)**
   - Intercepts NVIDIA NGX Ray Reconstruction (`NVSDK_NGX_D3D12_EvaluateFeature`) via D3D12 Enhanced Barriers — zero engine recompilation, pixel-locked `1920×1080` G-buffers (`0.26–1.38 px` reprojection error, `1.69 cm` adjacent depth consistency, `4.86°` camera-space normal agreement, hardware `stencil & 0x07` human segmentation **`IoU = 0.9963`**).
   - **Normal-Guided Canonical Object Fusion & 42-Landmark Contact Physics (`extract_contact_hoi.py`)**: tight oriented 3D bounding boxes + G-buffer non-skin surface recovery (`176.5 × 97.9 × 14.4 mm` smartphone slab, **`233.1×` tighter** than coarse spheres, **`0.9990` normal coherence**, `0.048 s` min TTC, `0.9950` antipodal force-closure) plus 16/24-view `<0.28 mm/px` macro scanning (`macro_object_scanner.py`).
   - **Hierarchical 4-Level Masks & 58-Joint Skeletons**: per-person instances, zero-extra-pass 12-class anatomical body parts, bilateral L/R hand masks, tight handheld-object masks, 58-joint full-body + 30 bilateral finger 3D skeletons, atomic intent timelines, and 360° float32 linear HDRIs.

2. **Cross-Engine Zero-Penetration Contact Physics Bridge (`bridge_handrender/`)**
   - **360° Linear Float32 HDRI Transfer**: lossless lighting injection into **SAPIEN 3.0.3 Vulkan RT + Blender 4.5 AgX OCIO** (`0.00023–0.00040 px` camera drift; `2.19°` SMPL-X arm angle error; `8.76 mm` wrist MPJPE).
   - **Stage-C Differentiable Exact-SDF Physics Optimization (`sapien_hoi_physics.py`)**: watertight parametric CAD asset swapping + `libigl` exact pseudonormal SDF autograd (`1.00e-12` gradient check) eliminating penetration (`4.888 → 0.000 mm` on `ep03`, `0.000 mm` / `0.0000 cm³` across all 6 v4.1 CAD objects) and verifying dynamic force-closure across **656 PhysX 240 Hz rollouts**.

---

## Complete Quantitative Benchmarks (Exp 1–5 + 656 SAPIEN PhysX Rollouts)

<p align="center">
  <img src="docs/assets/fig_exp5_obb_vs_mesh_contact.png" alt="Exp 5 Controlled 2x2 Causal Ablation: OBB vs Watertight Mesh x Raw IK vs Stage-C Exact-SDF Contact Physics" width="100%"/>
  <br/>
  <em><strong>Exp 5 Controlled 2&times;2 Causal Ablation (100% Open-Source SAPIEN / Matplotlib):</strong> Combining watertight CAD meshes with Stage-C Exact-SDF physics (Group D) achieves <strong>2.99&times;</strong> 3D Contact AUPRC (<code>0.1659 &rarr; 0.4964</code>) and <strong>&minus;91.1 pp</strong> penetration false-contact elimination (<code>100.0% &rarr; 8.86%</code>) zero-shot on strictly unseen objects &amp; unseen HDRIs.</em>
</p>

| Benchmark / Verification Suite | Evaluation Scope | Core Verified Result |
| --- | --- | --- |
| **Exp 1 · Sim2Real Human Segmentation** | Real *CORE4D* (CVPR'25, `120f`) + Unseen OOD (`21f`) | `mixed_20` (20 real + 63 synth) **beats `real_only_20` on real CORE4D** (`0.8671` vs `0.8657` PIoU) while curing outdoor OOD collapse (**`+17.72 pp`**; Neon Night **`0.607 → 0.910`, `+30.3 pp`**). Zero-shot `synth_only` reaches **`0.9049 mIoU`** on real CORE4D. |
| **Exp 2 · Multi-Task Dense 3D Geometry** | In-Domain EXO, Cross-Scene `bm08`, Cross-Lighting & EGO-POV | Quantifies EGO FoV scale shift (**`5.2×`** `δ1` recovery `0.095 → 0.491` via median scaling); proves Multi-Task Mask synergy improves OOD metric depth across every split (**`+8.3 pp`** `δ1` on `bm08`); Overcast normal median error **`8.66°`**. |
| **Exp 3 · Synchronized Multi-View 3D Geometry** | `1 EXO → 8 EXO + EGO` (`13` rigs, `170` pairs, `132` unseen SE(3)) | `1`-view `67.36 mm` → `8`-view **`6.36 mm`** (`100% PCK@5cm`); `8+EGO` achieves **`100%` coverage & `100%` occlusion recovery**; SE(3) FiLM cross-view predictor cuts unseen-scene 3D error **`-301.0 mm (-19.3%)`**. |
| **Exp 4 · Production Hand Model Stress Test** | `SAM3 FT-1219` zero-shot across `144f` (`129` present + `15` absent) | Close-up **`0.8891 IoU / 0.9413 Dice / 0.9790 Prec`** & **`0.0%` (`0/15`)** absent-hand FP, while diagnosing `-22.1 pp` L/R hand asymmetry (`R 0.5004` vs `L 0.2799`) and multi-person 2-slot saturation (`0.889 → 0.117`). |
| **Exp 5 · 2×2 Contact Causal Ablation** | `288` strictly unseen Soda Can & Compact Tool Box × Sunset/Night HDRI views | Group D (`Watertight Mesh + Stage-C SDF`) delivers **`2.99×` 3D AUPRC** (`0.1659 → 0.4964`), **`+20.1 pp` 3D F1** (`0.2895 → 0.4909`), **`2.85×` 2D IoU vs Mesh+Raw** (`0.1135 → 0.3234`), **`0.56 mm` Tip MAE** (`12.6× ↓`), and **`-91.1 pp` FCR-Pen** (`100.0% → 8.86%`). Counterfactual CAD adds **`+20.6%` AUPRC**. |
| **PhysX Verification A · 440 Counterfactual Gravity Rollouts** | `5` counterfactual open-CAD objects (2 unseen) × `4` `(m, μ)` × `11f` @ `240 Hz` | Drop rate drops **`8.9×`** (`81.4% → 9.1%`; **`0.0%` drop** on Thick Action-Cam & unseen Soda Can), median CoM@1s collapses **`494×`** (`2426.9 → 4.91 mm`), rotational drift drops `111.6° → 13.4°`, Ferrari-Canny `ε` rises `0.0015 → 0.0978`. |
| **PhysX Verification B · 216 v4.1 Grasp Stability Rollouts** | `6` watertight everyday CAD objects × `3` conditions × `3` stress tests × `4` `(m, μ)` @ `240 Hz` | `Static-Pen FAIL` (`12.976 mm` pen, `100.0%` drop, `0.0%` pass) → `Native+Stage-C PASS` (**`0.000 mm` / `0.0000 cm³`** across all 6 objects, **`4.88/5` active fingers**, **`ε = 0.0676`**, **`87.5%` pass**, **`9.29 mm` median drift**; **`0.0%` drop** on Spray Bottle, Coffee Cup, Smartphone & RFID Scanner). |

---

## Repository Layout

```text
Leonida-4D/
├── capture/                  # Non-invasive D3D12/NGX hook (C++20), v4.1 long-horizon/dome/macro orchestrator & QA gates
├── extraction/               # 14-modality decoder, normal-guided 42-landmark contact physics, object asset exporter, 8-panel MP4 renderer
├── bridge_handrender/        # SAPIEN 3.0.3 + Blender 4.5 HDRI bridge, Stage-C exact-SDF optimizer, 440+216 PhysX grasp auditors
├── benchmarks/               # PyTorch Sim2Real (Exp 1), dense 3D geometry (Exp 2), multi-view SE(3) (Exp 3), SAM3 (Exp 4), 2x2 contact (Exp 5)
├── docs/assets/              # 100% open-source copyright-free SAPIEN 3.0.3 & Matplotlib verification figures
├── hf_dataset_card/          # HuggingFace Dataset Card (MLGDT/Leonida-4D-SMPLX)
├── scripts/                  # Track B v3.0 PyArrow Parquet packager (MLCroissant 1.0 + safety audit) & HF upload CLI
├── paper/                    # Complete LaTeX manuscript, compiled PDF & submission documentation
└── website/                  # Self-contained GitHub Pages academic project website (https://steve-strange.github.io/Leonida-4D/)
```

---

## Quickstart

### 1. Load Public Track B v3.0 Parquet Dataset (`MLGDT/Leonida-4D-SMPLX`)
All public Track B configs are **100% copyright-free, zero-game-pixel, safety-filtered (`safe_everyday_hoi` only)** PyArrow Parquet tables with MLCroissant 1.0 metadata:

```python
from datasets import load_dataset

# 1. Pure-native 4-stage long-horizon 4D HOI kinematics (119 QA-passed episodes, 58-joint 3D + 6-DoF OBBs)
ds_lh = load_dataset("MLGDT/Leonida-4D-SMPLX", "long_horizon_4d_kinematics", split="train")

# 2. Synchronized multi-view dome geometry (120 v4mv 10-cam domes + clean v3/v1 domes)
ds_mv = load_dataset("MLGDT/Leonida-4D-SMPLX", "multiview_dome_geometry", split="train")

# 3. 16-view <0.28 mm/px macro hand-object 3D scans (120 v4mac + clean v3/v2 macros)
ds_mac = load_dataset("MLGDT/Leonida-4D-SMPLX", "macro_hand_object_3d", split="train")

# 4. 656 SAPIEN 3.0.3 PhysX 240Hz rollouts (216 v4 + 440 gravity) with inline Vulkan RT Image() renders
ds_physx = load_dataset("MLGDT/Leonida-4D-SMPLX", "sapien_physx_grasp_benchmark", split="train")

# 5. Complete Exp 1-5 benchmark tables, SAPIEN v4 aggregates & official split definitions
ds_bench = load_dataset("MLGDT/Leonida-4D-SMPLX", "benchmarks_eval_splits", split="train")

# 6. Backwards-compatible v1 Track B 3D metadata manifest
ds_legacy = load_dataset("MLGDT/Leonida-4D-SMPLX", "smplx_clean", split="train")

print(ds_lh[0]["episode_id"], ds_physx[0]["rollout_id"], ds_physx[0]["max_pen_mm"])
```

### 2. Extract Normal-Guided Contact Physics & Canonical 3D Object Assets
```bash
python extraction/extract_contact_hoi.py --episodes-root ./data/episodes --out-dir ./data/fine_contact_hoi
python extraction/export_hoi_object_assets.py --episodes-root ./data/episodes --out-dir ./data/object_asset_library
```

### 3. Run Stage-C Exact-SDF Optimization & SAPIEN 3.0.3 PhysX Grasp Stability Audits
```bash
python bridge_handrender/sapien_hoi_physics.py --help
python bridge_handrender/sapien_v4_grasp_stability_auditor.py --help
```

---

## Responsible Research & Licensing

- **Code**: Released under the canonical **Apache License 2.0** ([`LICENSE`](LICENSE)). Contains zero proprietary game binaries, executables, meshes, or textures.
- **Public Dataset (`MLGDT/Leonida-4D-SMPLX`)**: Released under [`DATA_LICENSE.md`](DATA_LICENSE.md) for non-commercial academic research — contains **zero game pixels** and **zero weapon/violence sequences** (`safety_tier == "safe_everyday_hoi"` only).

---

## Citation

```bibtex
@article{leonida4d2027,
  title   = {Leonida-4D: Synchronized Multi-Agent Egocentric-Exocentric 4D Human-Object Interaction and Dense Geometry from Modern Ray-Traced Worlds},
  author  = {Anonymous Authors},
  journal = {arXiv preprint},
  year    = {2027}
}
```
