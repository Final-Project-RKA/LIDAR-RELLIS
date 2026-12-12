"""Shared scenario harness: one environment for every scenario notebook (05-12).

Every scenario notebook calls the same stages in the same order and only changes
`CFG["model"]` and `CFG["method"]`:

    data.prepare      -> cached E002 points (+ raw xyz, pixel uv) and train-only scaler
    data.view_report  -> preprocessing / data-mining diagnostics of the model input view
    train.fit         -> 3 seeds, checkpoint by val mIoU
    evaluate.run      -> test metrics (360 / in-FOV, 14 / 13 classes), per-frame confusions
    postproc.run      -> kNN voting, TTA, temperature scaling (chosen on val, applied once to test)
    analysis.run      -> post-analysis (range, density, FOV, sequence, confusion graph, risk-coverage)
    xai.run           -> modality-specific explanations + faithfulness checks
    latent.run        -> latent-space analysis and deep visualisation
"""
