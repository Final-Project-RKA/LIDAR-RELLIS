# RULES.md — Experiment Conventions

Conventions for structured Kaggle experiments. Written for
[Data Slayer 4](https://www.kaggle.com/competitions/data-slayer-4/overview),
but every rule is competition-agnostic. Competition-specific facts live only in
`documents/COMPETITION.md` and in notebook config cells, never scattered through code.

Reference notebook for style: `contoh/contoh.ipynb` (HoloMine Task 1).

---

## 1. Competition Card

Competition facts live in `documents/COMPETITION.md`: slug, task, prediction
unit, submission format, metric, limits, deadline, and external-data rules.
Fill it before the first experiment and update it when facts change. Every
notebook reads these values from config, not from memory.

Write the metric as code in `src/metric.py` (or a config cell) and test it on
`sample_submission.csv` style input before any modeling.

---

## 2. Directory Layout

```
mlc/
├── AGENTS.md                # instructions for coding agents (root, so tools find it)
├── documents/
│   ├── RULES.md             # this file
│   ├── COMPETITION.md       # competition card (section 1)
│   └── EXPERIMENTS.md       # experiment log (section 8)
├── contoh/                  # reference notebooks, read-only
├── data/                    # raw competition data, read-only, never committed
│   ├── raw/                 # exact Kaggle download, unzipped
│   └── interim/             # caches: decoded frames, resized arrays, embeddings
├── pyproject.toml           # pinned deps + [tool.marimo] runtime config
├── notebook/                # section 4
│   ├── 00_eda.py            # marimo source: edited and run on molab
│   ├── 00_eda.ipynb         # deliverable: exported from molab, with outputs
│   ├── NN_<short_name>.py
│   └── NN_<short_name>.ipynb
├── src/                     # optional: code shared by 2+ notebooks
└── output/
    └── <exp_id>/            # one folder per experiment run (section 7)
```

Rules:

1. `data/raw/` is read-only. No notebook writes there.
2. Anything derivable from `data/raw/` goes to `data/interim/` and can be
   deleted and rebuilt at any time.
3. Code moves to `src/` only when a second notebook needs it. Until then it
   stays in the notebook.
4. Never commit data, weights, or `output/` artifacts larger than 10 MB.
5. The molab sandbox mirrors this layout under `/marimo/<slug>/`
   (section 4.4). Local copies of `notebook/` and `output/` are synced from
   molab after each run; data is downloaded on molab directly.

---

## 3. Experiment Identity

Every experiment has one ID, used in the notebook name, the output folder, the
log, and the Kaggle submission message.

Format: `E<NNN>_<short_name>` — for example `E007_dinov2_lstm_5fold`.

- `NNN` is zero-padded and never reused, even for failed runs.
- `short_name` is lowercase snake_case, at most 4 words, names the main idea.
- One experiment changes **one main idea** relative to its parent. If you
  change backbone and loss together, you cannot tell which one helped.
- Each experiment records its `parent` ID (the baseline it is compared to).

Notebook files: `notebook/NN_<short_name>.py` (marimo source) and
`notebook/NN_<short_name>.ipynb` (exported deliverable), where `NN` groups the phase
(`00` EDA, `01` baseline, `1x` features/preprocessing, `2x` models,
`3x` ensembles, `9x` final/inference).

---

## 4. Notebook Structure

Two rules decide where code runs and what gets delivered:

1. **All EDA, training, validation, and inference runs on molab**
   (section 4.4), never on a local machine or a Kaggle kernel.
2. **Every notebook output from molab is an `.ipynb` file** with all cell
   outputs included: `notebook/NN_<short_name>.ipynb`. This is the file
   teammates read, review, and attach to the experiment log.

The source is a **marimo** notebook (`notebook/NN_<short_name>.py`), because
molab runs marimo. The `.ipynb` is always generated from the `.py` with
`marimo export ipynb --include-outputs --sort top-down`; never edit an
exported `.ipynb` by hand. Edit the `.py` and export again. `contoh/` holds
read-only reference notebooks.

Every notebook follows this order. Headings are fixed so any teammate can find
the same section in any notebook. In marimo, a markdown "cell" is a cell that
returns `mo.md(...)`.

### 4.0 marimo rules

marimo runs cells as a dataflow graph, not top to bottom. These rules keep
that graph correct and keep long training jobs from rerunning by accident.

1. **Runtime config.** Set lazy execution in `pyproject.toml`, so editing a
   cell marks dependents stale instead of retraining them:

   ```toml
   [tool.marimo.runtime]
   on_cell_change = "lazy"
   auto_instantiate = false
   ```

2. **Unique global names.** marimo rejects a global defined in two cells.
   Use the section prefixes (`eda_`, `cfg_`, `a1_`) from section 5.1. Use a
   leading `_` for cell-local temporaries (`_fig`, `_ax`, `_row`); marimo
   keeps those private to the cell.
3. **No mutation across cells.** marimo does not track `df['x'] = ...` or
   `list.append` done in a later cell. Build a new object and give it a new
   name: `train_feat = add_features(train_raw)`.
4. **One cell, one job.** A cell either defines functions/constants or runs a
   step. Functions that are reused go in their own cell and are returned, so
   other cells depend on them explicitly.
5. **Guard expensive cells.** Training and extraction cells start with a
   run gate so they do not fire when the notebook opens:

   ```python
   @app.cell
   def _(mo, run_train, cfg, folds, train_feat):
       mo.stop(not run_train.value, mo.md('Klik **Train** untuk mulai.'))
       a1_result = run_cv(cfg, folds, train_feat)
       return (a1_result,)
   ```

   `run_train = mo.ui.run_button(label='Train')` lives in the config section.
   In script mode the gate must open on its own: set its default from
   `mo.app_meta().mode == 'script'` or a CLI flag (rule 7).
   `marimo export ipynb --include-outputs` runs the notebook in mode `edit`, so the
   gate must also open from a CLI flag (convention: `--run 1`), and the export
   command passes it: `... -f -- --exp-id <id> --run 1`.
6. **Cache heavy steps on disk.** Wrap feature extraction and per-fold
   training in `with mo.persistent_cache(name='<step>'):` or the
   `@mo.persistent_cache` decorator, in addition to the artifact files in
   section 7. The cache is a speed-up only; `output/<exp_id>/` stays the
   source of truth.
7. **Runs as a script.** Every notebook must also run headless on molab:

   ```bash
   python notebook/07_dinov2_lstm.py -- --exp-id E007_dinov2_lstm_5fold --folds 0,1,2,3,4
   ```

   Read CLI values with `mo.cli_args()` and merge them over `CFG` in the
   config cell. Full training runs use script mode in the background
   (section 4.4), not the editor.
8. **Lint before commit.** `marimo check notebook/` must pass (no multiply
   defined names, no cycles). Format with `ruff format`.
9. **UI only for control.** `mo.ui` widgets choose folds, toggle runs, and
   browse results. Final hyperparameters live in `CFG`, never only in a
   widget value, so script mode gives the same result.
10. **Export after every run.** When a run finishes, export the notebook to
    `.ipynb` with outputs (commands below). The export reruns the notebook,
    so heavy cells must hit their caches (rule 6) to keep it fast.

Commands:

| Purpose | Command |
|---|---|
| Edit | `marimo edit notebook/NN_name.py` |
| New notebook | `marimo new notebook/NN_name.py` |
| Headless full run | `python notebook/NN_name.py -- <args>` |
| Read-only app view | `marimo run notebook/NN_name.py` |
| **Deliverable notebook** | `python -m marimo export ipynb notebook/NN_name.py -o notebook/NN_name.ipynb --include-outputs --sort top-down -f -- --exp-id <id> --run 1` |
| Static report (optional) | `python -m marimo export html notebook/NN_name.py -o output/<exp_id>/report.html -f` |
| Lint | `marimo check notebook/` |
| Import old `.ipynb` | `marimo convert old.ipynb -o notebook/NN_name.py` |

### 4.1 Header cell (markdown)

- Competition name and task title.
- Team name and members.
- `Deskripsi Singkat`: 2–3 sentences on the task.
- `Tujuan`: what this notebook tests, the metric, and the parent experiment.
- Source link to the competition.

### 4.2 Top-level sections

```
# Import
# Load Data
# EDA                       (EDA notebooks only)
# Approach <k>: <title>     (one per approach in the notebook)
## 1. Setup
### [1.1] Install & Import
### [1.2] Konfigurasi
### [1.3] Load Data
## 2. Preprocessing
## 3. Feature Extraction    (if any)
## 4. Modeling
## 5. Evaluation
## 6. Submission
## 7. Kesimpulan dan batas interpretasi
```

Numbering rules:

- `#` = top-level part, no number.
- `##` = `[k]` or `k.` section number, restarts in each `#` part.
- `###` = `[k.m]` subsection.
- Each code cell sits under a heading. No orphan code cells.
- Each `###` heading has 1–3 sentences of markdown before the code: what the
  cell does and why. Prose language follows the team (Indonesian, as in
  `contoh/`). Code, identifiers, and column names stay English.

### 4.3 Cell rules

1. **Definition cells and run cells are separate.** A cell that defines
   functions has no side effects. The next cell calls them and shows output.
2. A notebook must pass a clean **headless script run on molab**
   (`python notebook/NN_name.py -- <args>`) and be exported to `.ipynb` with
   outputs before its result is logged.
3. No hidden state: marimo removes a deleted cell's globals, so a notebook
   that works in the editor works headless. Never bypass this with `global`,
   module-level mutation, or `globals()`.
4. Long jobs (feature extraction, training) write results to `data/interim/`
   or `output/<exp_id>/` and reload them on rerun if the cache key matches
   (section 7).
5. Each figure: return `_fig` (or `mo.mpl.interactive(_fig)`) as the cell's
   last expression, and save it to `output/<exp_id>/figures/`. Title includes
   split and `n`. Axis labels have units.
6. Keep printed output short: summaries and tables, not per-row logs. Use a
   progress bar for loops over more than about 100 items.

### 4.4 molab compute

molab is the only place notebooks run. The sandbox is reached from a local
terminal with `marimo pair` (token from the molab share dialog).

| Item | Convention |
|---|---|
| Project root | `/marimo/<slug>/` (e.g. `/marimo/ds4/`), same layout as section 2 |
| Data | `kaggle competitions download <slug> -p data/raw` run **on molab**, then unzip there |
| Kaggle token | `~/.kaggle/` on molab, mode `600`; copied only with the owner's approval; delete when the competition ends |
| Auth token for `marimo pair` | stored in a local temp file with mode `600`; pass `--token-file`, never paste it into code or logs |
| Python | the kernel venv (`sys.executable`); call marimo as `python -m marimo` |
| Packages | add with marimo's package manager (`ctx.packages.add`) or `uv`, and pin in `pyproject.toml` |

Running a job:

1. Upload or edit `notebook/NN_name.py` on molab.
2. Smoke test: `python notebook/NN_name.py -- --debug 1` in the background.
3. Full run in the background, detached from the pair call:
   `setsid nohup python notebook/NN_name.py -- <args> > output/<exp_id>/run.log 2>&1 < /dev/null &`.
   `marimo pair execute` calls time out after about a minute, so never run a
   long job in the foreground. Poll `run.log` instead, and keep every poll call
   (including any sleep inside it) under about 45 s. A timed-out call interrupts
   the kernel, and without `setsid` that signal also kills the background job.
4. Detect completion from the log (a final marker line such as
   `DEFINED ...` or `EXPORT_OK`), not from `pgrep -f <name>`; `pgrep -f`
   matches its own shell command and reports a finished job as running.
5. Export `notebook/NN_name.ipynb` with outputs (section 4.0 commands).
6. Sync back to the local repo: `notebook/NN_name.py`, `notebook/NN_name.ipynb`,
   and `output/<exp_id>/` (without `models/` and caches).
7. Large files leave molab in chunks; keep figures as PNG (≤ 2 MB each) so the
   `.ipynb` stays small enough to review.

The live notebook open in the molab editor belongs to whoever opened it.
Agents create new notebook files; they never overwrite or delete cells in a
notebook someone else has open.

---

## 5. Code Conventions

### 5.1 Naming

- Constants: `UPPER_SNAKE` with a section prefix, defined once in the config
  cell. Example: `EDA_SEED`, `CFG_IMG_SIZE`, `CFG_N_FOLDS`.
- Every global name is unique across the notebook (marimo enforces it).
  Cell-local temporaries start with `_`.
- EDA variables and helpers use the `eda_` prefix so they never collide with
  modeling code in the same kernel. Example: `eda_train`, `eda_scan_files()`.
- Approach-specific code may use a prefix such as `a1_`, `a2_` when several
  approaches share one notebook.
- Private helpers start with `_`.
- Function names are verbs: `load_data`, `build_transforms`, `run_cv`.

### 5.2 Configuration

All tunable values live in one config cell (`### [1.2] Konfigurasi`) as a
dict or dataclass. No magic numbers in later cells.

```python
CFG = dict(
    exp_id='E007_dinov2_lstm_5fold',
    parent='E004_dinov2_meanpool',
    seed=42,
    n_folds=5,
    img_size=224,
    max_frames=16,
    model='dinov2_vits14',
    lr=3e-4,
    epochs=20,
    batch_size=32,
)
```

In marimo, the config cell merges `mo.cli_args()` over these defaults, so
script runs can override `exp_id`, `folds`, or `epochs` without editing code.
The merged config is saved as `output/<exp_id>/config.json` at run start.

### 5.3 Reproducibility

1. One `seed_everything(seed)` call sets `random`, `numpy`, `torch`
   (CPU and CUDA), and `PYTHONHASHSEED`. Enable cuDNN determinism unless it
   costs more than 2x runtime; record the choice.
2. Pin package versions (including `marimo`) in `pyproject.toml` and repeat
   the exact `pip install` line in the `# Import` markdown cell. Record Python
   version, CUDA version, and GPU model.
3. Fold assignment is computed once, saved to `data/interim/folds.csv`, and
   reused by every experiment. Changing folds makes a new fold version
   (`folds_v2.csv`) and invalidates all OOF comparisons across versions.
4. Seeded results must reproduce to the 4th decimal of the CV metric on the
   same hardware.

### 5.4 Defensive checks

Validate at every data boundary and fail loudly with a clear message:

- Required files and folders exist (pattern from `contoh/`: collect missing
  paths, then `raise FileNotFoundError`).
- CSV columns match the expected schema exactly.
- No duplicate IDs; no train/test ID overlap.
- Every ID has a readable file (or every sequence folder has ≥ 1 frame).
- Labels fall inside the known class set.
- Merges use `validate='one_to_one'` (or the correct cardinality).
- Prediction arrays have the expected shape and no NaN/inf before scoring.

---

## 6. Validation Protocol

CV is the main decision signal. The public leaderboard is a noisy sanity check.

1. **Split by the true independent unit.** For sequence data, every frame of a
   sequence goes to the same fold. If sequences share a source (same video,
   subject, scene, or recording session), use `GroupKFold` /
   `StratifiedGroupKFold` on that group. Check for such groups during EDA
   (near-duplicate frames, matching metadata, file hashes).
2. Stratify by label when classes are imbalanced.
3. Default: 5 folds. Use repeated CV (e.g. 3×5) to confirm small gains.
4. **Everything fit on data is fit inside the fold:** scalers, PCA, target
   encoding, feature selection, class weights, thresholds, ensemble weights.
   Fitting these on full train before CV leaks.
5. Hyperparameter search uses nested CV or a fixed holdout that is never used
   for the final score. Report the outer score only.
6. Report per experiment: mean ± std of the metric across folds, the pooled
   OOF metric, and per-class metric for classification.
7. A change counts as an improvement only if the gain is larger than the fold
   std, or holds in repeated CV.
8. Track CV-vs-LB correlation in the log. If they disagree on 3+ experiments,
   stop modeling and investigate the split.

---

## 7. Artifacts and Caching

### 7.1 Output folder

Each run writes to `output/<exp_id>/`:

```
output/E007_dinov2_lstm_5fold/
├── config.json          # full CFG + env info (versions, GPU, git hash if any)
├── folds.csv            # copy or path of the fold file used
├── oof.csv              # id, fold, target, pred / per-class probabilities
├── test_pred.csv        # id, per-class probabilities (fold-averaged)
├── submission.csv       # exact file uploaded to Kaggle
├── metrics.json         # per-fold, mean, std, OOF, per-class
├── run.log              # stdout/stderr of the molab run
├── models/              # weights per fold (gitignored)
└── figures/             # confusion matrix, learning curves
```

Rules:

1. Always save **probabilities**, not only hard labels. Ensembles and
   threshold tuning need them.
2. OOF and test prediction files use the same `id` order as their source CSV.
3. Never overwrite an existing `output/<exp_id>/`. Rerun = new ID, or delete
   the folder on purpose first.

### 7.2 Caches

- Cache key = hash of the inputs that define the cache (data version,
  preprocessing params, model name). Store it in the file name or a sidecar
  JSON. Example: `data/interim/emb_dinov2_vits14_224_f16_<hash8>.npy`.
- On load, check the key and the row count. Mismatch → rebuild, do not reuse.

---

## 8. Experiment Log

`documents/EXPERIMENTS.md` holds one row per experiment, newest at the bottom. Fill it
right after the run, including failures.

```markdown
| ID | Parent | Change | CV mean ± std | OOF | LB public | Time | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| E001_baseline_meanpool | — | ResNet18 frame mean-pool | 0.612 ± 0.018 | 0.609 | 0.598 | 25m | keep | |
| E002_dinov2_meanpool | E001 | backbone → DINOv2-S | 0.671 ± 0.015 | 0.668 | 0.660 | 40m | keep | |
| E003_dinov2_lstm | E002 | mean-pool → LSTM | 0.664 ± 0.022 | 0.661 | — | 55m | drop | no gain > std |
```

Status values: `keep` (new best or ensemble candidate), `drop`, `bug`
(result invalid, explain), `wip`.

Below the table, add a short section per `keep` experiment: hypothesis,
result, and the next idea it suggests.

---

## 9. Experiment Workflow

Follow this order for every new idea:

1. **Hypothesis.** Write one sentence: "Changing X should improve the metric
   because Y." Pick the parent experiment.
2. **Copy the parent notebook** (`cp` the `.py`), rename with the new ID,
   change only X. Run `marimo check` on it.
3. **Smoke test on molab** in script mode on a small subset (e.g. 1 fold,
   5% of data, 1 epoch, via CLI args). It must run end to end and write every
   artifact.
4. **Full run on molab** in the background, logging to `output/<exp_id>/run.log`
   (section 4.4).
5. **Export** `notebook/NN_<short_name>.ipynb` with outputs and sync it,
   the `.py`, and `output/<exp_id>/` back to the local repo.
6. **Log** the result in `documents/EXPERIMENTS.md` before starting the next run.
7. **Submit** only if CV beats the current best, or to calibrate CV-vs-LB.
   Submission message = `<exp_id> cv=<mean>`.

Phase order for a new competition:

1. EDA (`00_eda.py` → `00_eda.ipynb`): schema, counts, class balance, missing/corrupt
   files, sequence lengths, image sizes, train-vs-test shift, group/leak
   checks. End with `Kesimpulan dan batas interpretasi`: what EDA shows and
   what it cannot show.
2. Metric + folds + trivial baseline (majority class / sample submission
   score) to verify the submission pipeline.
3. Simple strong baseline (pretrained backbone, simple pooling).
4. Single-idea experiments.
5. Ensembling from saved OOF probabilities (section 10).
6. Final selection (section 11).

---

## 10. Ensembling and Post-processing

1. Ensemble only models trained on the **same fold file**.
2. Fit blend weights, stacking models, and class thresholds on OOF
   predictions, inside a CV loop over the OOF rows. Report the nested score.
3. Prefer diverse members (different backbone, input view, or model family)
   over many seeds of one model. Check OOF correlation between members.
4. Post-processing (prior correction, per-class thresholds, label smoothing of
   predictions) is its own experiment ID with its own log row.

---

## 11. Submission and Final Selection

1. Every submission file passes a check before upload:
   - Columns equal `sample_submission.csv` columns, same order.
   - Row count and ID set equal `sample_submission.csv`.
   - Labels are in the valid class set and the right dtype (integer for DS4).
   - No NaN.
2. Upload with the CLI so the message is consistent:

   ```bash
   kaggle competitions submit data-slayer-4 \
     -f output/E007_dinov2_lstm_5fold/submission.csv \
     -m "E007_dinov2_lstm_5fold cv=0.684"
   ```

3. Record the LB score in `documents/EXPERIMENTS.md` the same day.
4. Final picks: one **best CV** submission and one **robust** submission
   (different family or ensemble, low fold std). Do not pick by public LB
   alone; the private split decides the result.
5. The final inference notebook (`9x_final.py`, delivered as
   `9x_final.ipynb`) must rebuild the chosen submission from saved weights or
   from scratch, in script mode on molab.

---

## 12. Kaggle Compliance

1. Read the Rules tab before using external data or pretrained weights. Log
   each external source with its link and license in the notebook header.
2. Never use test labels, hand-labeling of test data, or leaderboard probing.
3. Team members share code only within the team, unless the rules allow
   public sharing.
4. Never commit `~/.kaggle/kaggle.json`, the molab pair token, or any other
   token. Never print a token in a notebook, log, or exported `.ipynb`.

---

## 13. Definition of Done for an Experiment

An experiment is done when all of these are true:

- [ ] Source `.py` passes `marimo check` and runs clean headless on molab.
- [ ] `notebook/NN_<short_name>.ipynb` exported from molab with all outputs,
      and synced to the local repo.
- [ ] `output/<exp_id>/` contains `config.json`, `oof.csv`, `test_pred.csv`,
      `metrics.json`, `run.log`.
- [ ] CV reported as mean ± std plus OOF, with per-class scores.
- [ ] `documents/EXPERIMENTS.md` row filled, with status.
- [ ] Notebook ends with `Kesimpulan dan batas interpretasi`.
