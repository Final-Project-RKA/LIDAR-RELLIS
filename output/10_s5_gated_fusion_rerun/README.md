# S5 rerun (queue F3b), not the reported S5 result

A leftover duplicate queue (F3b) re-ran `notebook/10_s5_gated_fusion.ipynb` with the identical config and
seeds 0-2 between 09:47 and 10:27 UTC on 2026-12-08, writing into `output/10_s5_gated_fusion/` on molab after
the reported run (F3, 08:00-09:53) had finished. This folder is F3b's complete output, copied separately.

- The reported S5 numbers (EXPERIMENTS.md E011, the report, `13_comparison`) come from F3 in
  `output/10_s5_gated_fusion/`. F3's model weights were overwritten on molab and could not be recovered,
  so `models/` here are F3b's weights and match `metrics.json` in THIS folder only.
- `config.json` still says `out_name: 10_s5_gated_fusion` (the folder it was written to on molab).
- `log.txt` is the molab log file, so it contains F3's lines first, then F3b's.
- `metrics.json` has no `post.calibration_fixed`: F3b ran with the old temperature-scaling fit, so its
  `post.ece_after` is not valid (see `scripts/recalibrate.py`).
- Replication: test mIoU 360° F3b 0.3267 ± 0.0086 vs F3 0.3280 ± 0.0101 (post-proc 0.3296 vs 0.3280).
