# Project Card — RELLIS-3D Multimodal Point Segmentation

Single source of project facts (kept under the file name `RULES.md` expects).
Previous project files (Data Slayer 4) are archived in `documents/archive_ds4/`.

Proposal: `Datmin.pdf` / `paper/main.tex` (Final Project Data Mining, semester 3, 2025/2026).

## Facts

| Field | Value | Source |
|---|---|---|
| Task | Point-wise semantic segmentation of Velodyne VLP-32C scans; LiDAR-only (11 features) vs LiDAR+RGB (15 features) | proposal |
| Unit of prediction | One point; independent unit for splitting = frame (official split), grouped by sequence 00000–00004 | proposal |
| Dataset | RELLIS-3D, CC BY-NC-SA 3.0, https://github.com/unmannedlab/RELLIS-3D | README |
| Classes | 20 raw IDs → void (0) + 14 active: grass, tree, pole, water, vehicle, log, person, fence, bush, concrete, barrier, puddle, mud, rubble | `rellis.yaml` learning_map |
| Raw → learning | 0,1,7,9,10,12 → 0 (void); 3→1, 4→2, 5→3, 6→4, 8→5, 15→6, 17→7, 18→8, 19→9, 23→10, 27→11, 31→12, 33→13, 34→14 | `rellis.yaml` |
| Velodyne labels | transferred from Ouster labels (not hand-labelled) | README changelog 01/24/2022 |
| Official split | image split: train 3302 / val 983 / test 1672 frames | proposal (verify in E000) |
| Training subset | 1500 frames (900/225/375), 40% rare-class quota, 60% proportional per sequence | proposal |
| Metric (primary) | mIoU over 14 classes, void ignored; also OA, macro/weighted F1, per-class IoU; reported 360° and in-FOV | proposal |
| Compute | molab primary (RTX PRO 6000 96 GB, RAM 160 GB); fallback: local `/mnt/windows/rellis3d_data` or Google Colab | team decision 2026-12-06 |
| Deadline | TODO | |

## Downloads (Google Drive IDs from the README)

| Item | Size | Drive ID |
|---|---|---|
| Velodyne SemanticKITTI format (.bin) | 5.58 GB | `1PiQgPQtJJZIpXumuHSig5Y6kxhAzz1cz` |
| Velodyne annotation SemanticKITTI (.label) | 143.6 MB | `1n-9FkpiH4QUP7n0PnQBp-s7nzbSzmxp8` |
| Full images (Basler) | 11 GB | `1F3Leu0H_m6aPVpZITragfreO_SGtL2yV` |
| Image split file | 44 KB | `1zHmnVaItcYJAWat3Yti1W_5Nfux194WQ` |
| Ouster LiDAR split file | 75 KB | `1raQJPySyqDaHpc53KPnJVl3Bln6HlcVS` |
| Camera intrinsic | 2 KB | `1NAigZTJYocRSOTfgFBddZYnDsI_CSpwK` |
| Basler camera → Ouster | 3 KB | `19EOqWS9fDUFp4nsBrMCa69xs9LgIlS2e` |
| Velodyne → Ouster | 3 KB | `1T6yPwcdzJoU-ifFRelLtDLPuPQswIQwf` |

Drive may throttle downloads ("wait 24h"). Fallback: Baidu mirror in the README.

## Settled facts (E000/E001/E002)

- Pairing: image `frameNNNNNN-<ts>.jpg` ↔ Velodyne `NNNNNN.bin` / `.label`, same sequence. 5950 of 5957 split frames complete (3302 train / 980 val / 1668 test).
- Calibration: `T_cam←vel = inv(T_transforms) @ T_vel2os1`, per sequence (`src/eda_pass.cam_from_vel`). Brown-Conrady distortion + `r2 < 1.0` guard (`calib_agree = 71.78%`).
- Official split per sequence: train 00000/00002/00003/00004; val 00000/00001; test 00000/00001/00002. Val lacks `water`, `pole`, `vehicle`, `fence` (checkpoint `val mIoU` monitors 10 present classes).
- Image labels (`image_label_id.zip`, Drive `16URBUQn_VOGvUqfms-0I8HHKMtjPHsu5`) used only to verify calibration and label noise (`person` 4.2% pixel agreement).
- Preprocessing spec (`E002_features`, `src/features.py`): labels mapped to `0..13` (`y = learn_id - 1`), `void` dropped, `1–50 m` range, `0.08 m` voxel, no cap on `val`/`test` (and `train` full-voxel by default), `local_context(cell=0.5)` computed before any subsampling, per-frame `p2–p98` RGB exposure normalization, train-only `z-score` (RGB stats over `in_fov == 1` only; out-of-FOV RGB zeroed AFTER standardization).
- Git rule (HARD): NEVER run `git push` unless the user gives an exact explicit push command.

## Scenarios S0–S7 (supersede the earlier 5-scenario plan)

All scenarios run in one environment (`src/harness/`, cache `data/interim/scn_v1`, train-only scaler, seeds 0/1/2, ckpt by val mIoU, test once) and differ only in `CFG["model"]`/`CFG["method"]`. Each notebook has the same sections: preprocessing view → training → evaluation → post-processing (chosen on val) → post-analysis → xAI → latent space.

| Scenario | Notebook | Model | Method | Question |
|---|---|---|---|---|
| S0 | `05_s0_gbdt` | XGBoost, 15 feats | log-loss + global data mining (CMI, confident learning, adversarial val.) | upper bound of hand-made features |
| S1 | `06_s1_mlp_lidar` | PointMLPNet, 11 feats | unweighted CE | point-wise LiDAR reference |
| S2 | `07_s2_mlp_fusion` | PointMLPNet, 15 feats | unweighted CE | value of per-point RGB |
| S3 | `08_s3_pointunet_lidar` | kNN Point U-Net (pure PyTorch; spconv unavailable) | CE + Lovász | value of learned spatial context |
| S4 | `09_s4_camera` | frozen ResNet-34 feats + MLP (in-FOV) | CE | camera-only information |
| S5 | `10_s5_gated_fusion` | Point U-Net + ResNet, gated fusion | CE + Lovász | value of feature fusion |
| S6 | `11_s6_gated_fcm` | same as S5 | L_FCM (aux L/C, KD, InfoNCE, uncertainty, modality dropout) | value of the multimodal loss |
| S7 | `12_s7_salsanext` | SalsaNext range image 64×1024 | CE + Lovász | bridge to SOTA |
| — | `13_comparison` | — | paired bootstrap + Holm, CKA, Pareto, SOTA context | |

Notebooks are generated by `scripts/build_scenarios.py`; smoke test with `SCN_DEBUG=1`.

## Changelog

| Date | Change |
|---|---|
| 2026-12-01 | Card created for RELLIS-3D; DS4 card archived. |
| 2026-12-01 | Pairing, calibration convention, split layout settled by E000_data / E001_eda. |
| 2026-12-08 | Replaced the 5-scenario plan with scenarios S0–S7 (shared harness, notebooks 05–13). |
| 2026-12-08 | S0–S7 + comparison executed on molab (E006–E014). Best: S3 Point U-Net 0.366 ± 0.007 test mIoU; fusion (S5/S6) no measurable test gain. Fixed temperature-scaling fit (recomputed via `scripts/recalibrate.py`); Grad-CAM pointing and IG group shares flagged as not faithful. |
| 2026-12-06 | Added E002_features preprocessing spec, 5 experimental scenarios, compute fallback, and no-push rule. |
| 2026-12-08 | Section 8 (sensor/model visualisation, calibration, clustering, boundary and label-noise analysis) added to notebooks 05–12 and section 7 (cross-scenario agreement, complementarity, frame difficulty) to notebook 13 (E015); figures now embedded in all scenario notebooks. Key finding: LiDAR and camera labels agree on only 80.6% of in-FOV test points. |