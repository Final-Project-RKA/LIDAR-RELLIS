# Experiment Log — RELLIS-3D

One row per experiment, newest at the bottom, including failures. Format and
status values: `documents/RULES.md` section 8. Primary metric: test mIoU
(14 classes), model selection on val mIoU only.

Frame list: `data/interim/selected_frames.txt` (version: v1, 2026-12-01, seed 42, rare_min_points 20; copy in `output/01_data/`)

Notebooks and outputs share one number per stage:

| Experiment | Notebook | Output |
|---|---|---|
| E000_data | `notebook/01_data.ipynb` | `output/01_data/` |
| E001_eda | `notebook/02_eda.ipynb` | `output/02_eda/` |
| E002_features | `notebook/03_preprocessing.ipynb` | `output/03_preprocessing/` |
| E003_baseline | `notebook/04_modeling.ipynb` (Approach 1) | `output/04_modeling/baseline/` |
| E004_ablation | `notebook/04_modeling.ipynb` (Approach 2) | `output/04_modeling/ablation/` |
| E005_xai | `notebook/04_modeling.ipynb` (Approach 3) | `output/04_modeling/xai/` |

## Log

| ID | Parent | Change | val mIoU | test mIoU | test mIoU in-FOV | Time | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| E000_data | — | inventory, Velodyne↔image pairing by frame index, label audit, stratified 1500-frame selection | — | — | — | 2s scan (molab) | keep | 5957 listed → 5950 complete (7 end-of-sequence frames lack .bin); 0 len mismatch / NaN / unknown id; val has no water/pole/vehicle/fence |
| E001_eda | E000_data | full EDA on all 5950 frames (one parallel pass + calibration check) | — | — | — | 60s pass (molab, 16 workers) | keep | calib T_cam←vel = inv(T_transforms)·T_vel2os1 (label agree 71.8%); FOV median 15.3%; `person` label likely transfer artefact (4.2% pixel agreement, 99.7% of frames); RGB KS shift train→val 0.37–0.38; cap 8000 drops ~59% of voxel points; subset JS ≤ 0.0018 |
| E002_features | E001_eda | 15-dim multimodal preprocessing on 1500 stratified frames (labels 0..13, voxel 0.08m, no cap, p2–p98 RGB norm, train-only masked z-score) | — | — | — | 93.2s (local 4 workers, `/mnt/windows`) | keep | train 17,776,296 pts (15.51% in-FOV, 14 cls), val 4,782,504 pts (14.30% in-FOV, 10 cls), test 6,800,445 pts (15.93% in-FOV, 14 cls; water=4 pts); 0 NaN/Inf, out-of-FOV RGB=0.0 verified |
| E003_baseline | E002_features | PointMLPNet Model A (11 LiDAR feats) vs Model B (+4 RGB/FOV), 3 seeds, class-weighted CE, AdamW, 30 ep, ckpt by val mIoU | A 0.2062 ± 0.0007 / B 0.2118 ± 0.0010 | A 0.1576 ± 0.0027 / B 0.1589 ± 0.0022 | A 0.1495 ± 0.0031 / B 0.1543 ± 0.0035 | ~2 min/run (molab GPU, fused AdamW) | keep | per-frame paired Δ(B−A) n.s.: 360° +0.0001 [−0.0012, +0.0014], in-FOV −0.0036 [−0.0100, +0.0025]; in-FOV IoU B−A concrete +0.134, grass +0.063, mud +0.028 vs bush −0.086, tree −0.063; best ckpt at ep 2–10; found E002 fit_scaler float32 bug (train mean up to 0.069) |
| E005_xai | E003_baseline | xAI on E003 models: permutation importance, IG + Grad×Input, deletion/insertion faithfulness, RGB counterfactuals, embedding, calibration | — | — | — | ~5 min (molab GPU) | keep | local context most important (Δ mIoU 0.078); IG most faithful (deletion AUC B 0.179 vs random 0.299); B in-FOV: shuffle colours 0.127, camera_off 0.158 (> original 0.154); 5-NN flat classes 0.615→0.656; ECE in-FOV 0.116→0.056 |
| E004_ablation | E003_baseline | one-component ablations of Model B (feature groups, class weighting, residual blocks), 3 seeds each | full 0.2118; best `unweighted_ce` 0.2350 | full 0.1589; `unweighted_ce` 0.1845 | full 0.1543; `unweighted_ce` 0.1749 | ~2 min/run, 27 new runs | keep | Δ test vs full: unweighted_ce +0.026 ± 0.004, no_local −0.035 ± 0.002, no_intensity −0.006 ± 0.000, no_rgb −0.002 (in-FOV −0.011 ± 0.001), no_fov_flag in-FOV +0.007 ± 0.004; xyz/range/angles each ~0 (redundant); no_resblocks ≈ full → next: unweighted CE baseline |
