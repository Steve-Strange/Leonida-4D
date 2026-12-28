---
license: cc-by-nc-4.0
language:
- en
pretty_name: "Leonida-4D (SMPL-X & Fine-Grained 3D HOI Clean Track)"
size_categories:
- n<1K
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
- sim2real
configs:
- config_name: smplx_clean
  default: true
  data_files:
  - split: train
    path: smplx_clean/metadata.jsonl
---

# Dataset Card for Leonida-4D (`MLGDT/Leonida-4D-SMPLX`)

- **Project Website**: [https://steve-strange.github.io/Leonida-4D/](https://steve-strange.github.io/Leonida-4D/)
- **Open-Source Code & Paper**: [https://github.com/Steve-Strange/Leonida-4D](https://github.com/Steve-Strange/Leonida-4D)

## Dataset Summary

**`MLGDT/Leonida-4D-SMPLX`** is the **100% copyright-free, zero-game-pixel, safety-filtered public track (Track B)** of **Leonida-4D**: a synchronized multi-agent Egocentric (EGO) + Exocentric (EXO) 4D Human-Object Interaction (HOI) and fine-grained contact physics benchmark bridged to open-source **SMPL-X / MANO + SAPIEN 3.0.3 / Blender 4.5**.

### What Is Included in This Public Track (`smplx_clean`)
1. **Calibrated 3D Multi-View Geometry & 58-Joint Skeletons** (`smplx_clean/annotations_3d_only/`): Calibrated camera intrinsics/extrinsics (`K, R, t`, `0.26–1.38 px` reprojection error) and 58-joint full-body + 30 bilateral finger 3D skeletons across synchronized multi-view dome (`E01-04` / `Cube 1.5`) + EGO setups.
2. **58-Joint Dynamic Kinematic Motion Trajectories** (`smplx_clean/motions_58joint/`): `.npz` trajectories ready for SMPL-X/MANO retargeting.
3. **Safe Everyday Temporal HOI Intent & 6-DoF Hand-Object Rigs** (`smplx_clean/episodes_3d_intent/` & `smplx_clean/hoi_object_assets/`): Atomic intent timelines, canonical normal-guided 3D everyday object point clouds (`.ply`), and synchronized 6-DoF relative hand-object dynamic rigs (`T_wrist(t)`, `T_obj(t)`, `T_hand<-obj(t)`).
4. **Open-Source SAPIEN 3.0.3 / Blender 4.5 Renders & Quantitative Benchmark Figures** (`smplx_clean/sapien_renders/` & `smplx_clean/benchmarks/`): Zero-penetration Stage-C exact-SDF contact optimization (`4.888 → 0.000 mm` max penetration, `28.72 → 1.16 mm` fingertip contact gap, `0% → 100%` stable `<5 mm` contact) and Exp 1–4 benchmark plots.

---

## Strict Content-Safety & IP Compliance Policy

- **Zero Weapons / Zero Violence (`safe_everyday_hoi` Only)**: All simulator actions involving firearms, reloading, or interpersonal violence are strictly tagged `restricted_combat_weapon`, excluded from all model training, excluded from robotic retargeting, and **100% excluded** from this public dataset.
- **Zero Proprietary Game Pixels or Assets**: This public track contains **zero raw game screenshots, zero game textures, zero game binaries, and zero extracted proprietary game meshes**. All visual figures are open-source SAPIEN/SMPL-X renders or quantitative Matplotlib/PIL charts.

---

## Usage

```python
from datasets import load_dataset

ds = load_dataset("MLGDT/Leonida-4D-SMPLX", "smplx_clean")
print(ds["train"][0])
```

## License

Code is released under **Apache 2.0**. Derived 3D kinematic annotations, canonical reconstructions, and open-source SAPIEN/SMPL-X renders are released strictly for **non-commercial academic research** under `DATA_LICENSE.md`.
