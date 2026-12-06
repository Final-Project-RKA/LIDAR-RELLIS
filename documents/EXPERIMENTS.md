# Experiment Log — RELLIS-3D

One row per experiment, newest at the bottom, including failures. Format and
status values: `documents/RULES.md` section 8. Primary metric: test mIoU
(14 classes), model selection on val mIoU only.

Frame list: `data/interim/selected_frames.txt` (version: v1, 2026-12-01, seed 42, rare_min_points 20; copy in `output/E000_data/`)

## Log

| ID | Parent | Change | val mIoU | test mIoU | test mIoU in-FOV | Time | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| E000_data | — | inventory, Velodyne↔image pairing by frame index, label audit, stratified 1500-frame selection | — | — | — | 2s scan (molab) | keep | 5957 listed → 5950 complete (7 end-of-sequence frames lack .bin); 0 len mismatch / NaN / unknown id; val has no water/pole/vehicle/fence |
| E001_eda | E000_data | full EDA on all 5950 frames (one parallel pass + calibration check) | — | — | — | 60s pass (molab, 16 workers) | keep | calib T_cam←vel = inv(T_transforms)·T_vel2os1 (label agree 71.8%); FOV median 15.3%; `person` label likely transfer artefact (4.2% pixel agreement, 99.7% of frames); RGB KS shift train→val 0.37–0.38; cap 8000 drops ~59% of voxel points; subset JS ≤ 0.0018 |
