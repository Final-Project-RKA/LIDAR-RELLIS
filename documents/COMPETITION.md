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
| Compute | molab only (`documents/RULES.md` 4.4) | team decision 2026-12-01 |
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

## Settled facts (E000/E001)

- Pairing: image `frameNNNNNN-<ts>.jpg` ↔ Velodyne `NNNNNN.bin` / `.label`, same sequence. 5950 of 5957 split frames complete.
- Calibration: `T_cam←vel = inv(T_transforms) @ T_vel2os1`, per sequence (`src/eda_pass.cam_from_vel`). Distortion from proposal.
- Official split per sequence: train 00000/00002/00003/00004; val 00000/00001; test 00000/00001/00002. Val lacks water, pole, vehicle, fence.
- Image labels (`image_label_id.zip`, Drive `16URBUQn_VOGvUqfms-0I8HHKMtjPHsu5`) used only to verify calibration and label noise.

## Changelog

| Date | Change |
|---|---|
| 2026-12-01 | Card created for RELLIS-3D; DS4 card archived. |
| 2026-12-01 | Pairing, calibration convention, split layout settled by E000_data / E001_eda. |
