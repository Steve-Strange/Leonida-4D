# Leonida-4D: Synchronized Multi-Agent Egocentric-Exocentric 4D Human-Object Interaction, Fine-Grained Contact Physics & Dense Geometry

[![Paper](https://img.shields.io/badge/Paper-PDF%20%26%20LaTeX-b31b1b.svg)](paper/main.tex)
[![Project Page](https://img.shields.io/badge/Website-GitHub%20Pages-0969da.svg)](https://steve-strange.github.io/Leonida-4D/)
[![Dataset](https://img.shields.io/badge/HuggingFace-MLGDT%2FLeonida--4D--SMPLX-ffd21e.svg)](https://huggingface.co/datasets/MLGDT/Leonida-4D-SMPLX)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green.svg)](LICENSE)
[![Safety](https://img.shields.io/badge/Safety-Zero%20Weapons%20%7C%20Safe%20Everyday%20HOI-2ea44f.svg)](DATA_LICENSE.md)

**Leonida-4D** is an open-source multi-modal 4D capture pipeline, fine-grained hand-object contact physics framework, cross-engine **SMPL-X/MANO + SAPIEN/Blender** bridge, and generalization benchmark suite designed to overcome the **"Sterile Studio Trap"** of indoor laboratory HOI datasets (*ContactPose*, *GRAB*, *DexYCB*, *ARCTIC*, *OakInk2*, *CORE4D*, *GigaHands*) while providing dense calibrated 3D geometry and contact physics missing from existing outdoor/game datasets (*Playing for Data*, *GTA-IM*, *CounterStrike-25K*, *Ego-Exo4D*).

> **Strict Content-Safety Policy**: All simulator actions involving weapons, firearms, reloading, or interpersonal violence are automatically tagged `restricted_combat_weapon`, strictly excluded from all training splits, excluded from robotic retargeting, and excluded from all public releases (GitHub, Project Page, and HuggingFace). Public releases contain **`safe_everyday_hoi`** interactions only (smartphone manipulation, food/drink/bar, carrying tools/props, fitness, social gestures/dance, and crowd navigation).

---

## Key Highlights

1. **Non-Invasive 14-Modality Engine Interception & Macro Scanning (`capture/` & `extraction/`)**
   - Intercepts NVIDIA NGX Ray Reconstruction (`NVSDK_NGX_D3D12_EvaluateFeature`) via D3D12 Enhanced Barriers — zero engine recompilation, pixel-locked `1920×1080` G-buffers (`0.26–1.38 px` reprojection error, `1.69 cm` adjacent depth consistency, `4.86°` camera-space normal agreement, hardware `stencil & 0x07` human segmentation **`IoU = 0.9963`** vs hide-pass depth difference).
   - **Normal-Guided Canonical Object Fusion & 42-Landmark Contact Physics (`extract_contact_hoi.py`)**:
     - Entity-direct tight oriented 3D bounding boxes + G-buffer non-skin surface recovery restore occluded grip surfaces (`176.5 × 97.9 × 14.4 mm` smartphone slab, **`233.1×` tighter** than coarse spheres, **`0.9990` multi-frame normal coherence**), per-phalanx millimeter distances (`3.83 mm` bimanual smartphone contact, `0.048 s` pre-contact TTC, `0.9950` antipodal force-closure), and `<0.25 mm/px` 24-view macro turntable scanning (`macro_object_scanner.py`).
   - **Hierarchical 4-Level Masks & 58-Joint Skeletons**: Per-person instances, zero-extra-pass 12-class body parts, bilateral L/R hand masks, tight oriented handheld-object masks, 58-joint full-body + 30 bilateral finger 3D skeletons, atomic intent timelines, and 360° float32 linear HDRIs.

2. **Cross-Engine Zero-Penetration Contact Physics Bridge (`bridge_handrender/`)**
   - **360° Linear Float32 HDRI Transfer**: Seamless zero-artifact lighting injection into **SAPIEN 3.0.3 Vulkan RT + Blender 4.5 AgX OCIO** (`0.00023–0.000397 px` camera drift).
   - **Stage-C Differentiable Exact-SDF Physics Optimization (`sapien_hoi_physics.py`)**:
     - Watertight object reconstruction (Delaunay Alpha-Shape `med err = 1.01 mm`) + open-source parametric CAD asset swapping (`8.70 × 1.00 × 15.00 cm` smartphone, 1,922v/3,840f) + `libigl` exact pseudonormal SDF autograd (`1.00e-12` gradient check).
     - On `ep03` everyday smartphone grasp (22 frames): reduces max penetration **`4.888 → 0.000 mm`**, penetration volume **`0.480 → 0.000 cm³`**, mean 5-fingertip gap **`28.72 → 1.16 mm`** (`T/I/M/R/P = 0.9/1.5/1.1/1.4/0.9 mm`), and lifts stable `<5 mm` grasp contact from **`0.0% → 100.0%`** with full 778-vertex MANO & object contact heatmaps.

3. **Quantitative Generalization Benchmarks (`benchmarks/`)**

| Benchmark | Core Verified Finding |
| --- | --- |
| **Exp 1 · Sim2Real Human Segmentation** (`Real CORE4D (CVPR'25) 120f` + `Unseen OOD 21f`) | `mixed_20` (20 real + 63 synthetic) **beats `real_only_20` on real CORE4D** (`0.8671` vs `0.8657` PIoU) while curing outdoor OOD collapse (**`+17.72 pp`**; Neon Night **`0.607 → 0.910`, `+30.3 pp`**). Zero-shot `gta6_only` reaches **`0.9049 mIoU`** on real CORE4D. |
| **Exp 2 · Multi-Task Dense 3D Geometry** (`Depth + Normals + Mask`) | Quantifies EGO FoV scale shift (`5.2×` `δ1` recovery `0.095 → 0.491` via median scaling); proves Multi-Task Mask synergy improves OOD metric depth across every split (**`+8.3 pp`** `δ1` on `bm08`); Overcast normal median error **`8.66°`**. |
| **Exp 3 · Synchronized Multi-View 3D Geometry** (`CS2-25K` Paradigm) | 1-view `67.36 mm` → 8-view **`6.36 mm`** (`100% PCK@5cm`); `8+EGO` achieves **`100%` coverage & occlusion recovery**; SE(3) FiLM cross-view predictor cuts unseen-scene 3D error **`-301.0 mm (-19.3%)`**. |
| **Exp 4 · Production Hand Model Stress Test** (`SAM3 FT-1219`, `144f`) | Zero-shot close-up **`0.8891 IoU / 0.9413 Dice / 0.9790 Prec`** & **`0.0%` (`0/15`)** absent-hand FP, while surfacing `-22.1 pp` L/R hand asymmetry (`R 0.5004` vs `L 0.2799`) and multi-person 2-slot collapse (`0.889 → 0.117`). |

---

## Repository Layout

```text
Leonida-4D/
├── capture/                  # Non-invasive D3D12/NGX hook (C++20), Agent Director, 24-view macro scanner, engine fine-HOI spec & Atlas
├── extraction/               # 14-modality decoder, normal-guided 42-landmark contact physics, object asset exporter, 8-panel MP4 renderer
├── bridge_handrender/        # SAPIEN 3.0.3 + Blender 4.5 HDRI bridge, SMPL-X/MANO Stage-C exact-SDF physics & 4D animator
├── benchmarks/               # PyTorch Sim2Real, dense 3D geometry, multi-view SE(3), SAM3 stress test & OBB-vs-Mesh contact ablation
├── hf_dataset_card/          # HuggingFace Dataset Card (MLGDT/Leonida-4D-SMPLX)
├── scripts/                  # Safety-filtered dataset packager (Track B Copyright-Free SMPL-X) & HuggingFace upload CLI
├── paper/                    # Complete LaTeX manuscript (main.tex, references.bib, figures/, SUBMISSION_GUIDE.md, FINE_GRAINED_HOI_UPGRADE.md)
└── website/                  # Self-contained GitHub Pages academic project website (https://steve-strange.github.io/Leonida-4D/)
```

---

## Quickstart

### 1. Load Public Track B Dataset (`MLGDT/Leonida-4D-SMPLX`)
```python
from datasets import load_dataset

# 100% copyright-free, zero-game-pixel, safety-filtered everyday 3D HOI + SMPL-X/MANO + SAPIEN subset
ds = load_dataset("MLGDT/Leonida-4D-SMPLX", "smplx_clean")
print(ds["train"][0])
```

### 2. Extract Normal-Guided Contact Physics & Canonical 3D Object Assets
```bash
python extraction/extract_contact_hoi.py --episodes-root ./data/episodes --out-dir ./data/fine_contact_hoi
python extraction/export_hoi_object_assets.py --episodes-root ./data/episodes --out-dir ./data/object_asset_library
```

### 3. Run Stage-C Zero-Penetration SAPIEN/MANO 4D Physics Refinement
```bash
python bridge_handrender/sapien_hoi_physics.py --help
```

---

## Responsible Research & Licensing

- **Code**: Released under **Apache 2.0** (`LICENSE`). Contains zero proprietary game binaries, executables, meshes, or textures.
- **Public Dataset (`MLGDT/Leonida-4D-SMPLX`)**: Released under `DATA_LICENSE.md` for non-commercial academic research — contains **zero game pixels** and **zero weapon/violence sequences** (`safety_tier == "safe_everyday_hoi"` only).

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
