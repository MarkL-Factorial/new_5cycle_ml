# cell_lifetime

Cycle-life regression and survival models for battery cells. Sibling
package to `cell_classifier/` — imports from it as a read-only consumer
and **never** modifies it.

Predicts, from the 12 `fs_cv` features of a cell's first 5 regular
cycles:

- **Classification** (XGBoost) — pass/bad at N ∈ {200, 300, 400} (mirrors `cell_classifier`'s RF baseline)
- **Regression** (XGBoost, EBM) — cycle-life = `last_fade_cycle`, with Box-Cox / log / sqrt target transform
- **Survival** (XGBoost-AFT, Random Survival Forest) — censoring-aware cycle-life modeling for the 58% of cells that haven't yet faded

## Install

```bash
source /home/mliao/miniconda3/etc/profile.d/conda.sh && conda activate mldashboard
pip install -e .[xgb,ebm,survival]    # full
pip install -e .[xgb,ebm]              # P1 (regression spine)
```

## Usage

```bash
# Classification (smoke; expect AUC within ~5pt of cell_classifier's RF)
cell-lifetime run --task classification --model-config configs/xgb_classifier.yaml \
    --N 300 --db-version A2.2 --baseline-cycle 1 --feature-subset fs_cv \
    --tuning-protocol tune_inner_cv

# Regression (log target)
cell-lifetime run --task regression --model-config configs/xgb_regressor.yaml \
    --N 300 --db-version A2.2 --baseline-cycle 1 --feature-subset fs_cv \
    --tuning-protocol tune_inner_cv --target-transform log

# Regression (Box-Cox target, EBM)
cell-lifetime run --task regression --model-config configs/ebm_regressor.yaml \
    --N 300 --db-version A2.2 --baseline-cycle 1 --feature-subset fs_cv \
    --tuning-protocol tune_inner_cv --target-transform boxcox
```

Each run writes to `out/runs/{task}/{slug}/` with a `manifest.json` and
per-seed metrics.

## Production: training + daily inference

The production surface has three subcommands that compose into a
"train once, infer daily" workflow:

```bash
# 1. Train the K-seed ensemble on the labeled cohort (~monthly cadence,
#    or whenever cohort grows by ~50 cells). Persists joblibs +
#    predict_manifest.json into results/run/<ts>/models_<ts>/.
cell-lifetime production --trials 50 --inner-cv 5 --ensemble-seeds 10

# 2. (One-shot) score arbitrary cells with the persisted ensemble. No
#    retraining. Default reads from the manifest paths.
cell-lifetime predict --run-dir results/run/latest

# 3. (Cron) daily refresh: re-resolve cell_features.parquet from
#    ml_label_preprocess's _latest bundle, score every cell, swap
#    results/inference/latest atomically. Idempotent — skips when
#    inputs haven't changed.
cell-lifetime refresh-inference
```

**Daily inference (production):** wire `refresh-inference` into cron
via `scripts/cron_daily_inference.sh`. The script runs three
upstream-to-downstream steps under an exclusive `flock -n` guard:

1. `bat-refresh` — toolkit re-runs normalize + detect + build-registry
   from raw parquets. Self-heals stale `_annotations.parquet` (the
   AR4853 case where a per-cell `bat-detect` ran without a follow-up
   `bat-build-registry`). ~4 min on the 483-cell cohort.
2. `preprocess.py --features --all` — rebuilds `cell_features.parquet`
   from the now-fresh registry.
3. `cell-lifetime refresh-inference` — re-scores cells and atomically
   swaps `results/inference/latest`. Has its own freshness gate;
   re-runs early-exit in ~50 ms when nothing upstream changed.

```cron
# m h dom mon dow command
  0 4 *   *   *  /mnt/data/mliao/battery-ml-workbench/new_5cycle_ml/cell_lifetime/scripts/cron_daily_inference.sh
```

The `flock -n` guard means concurrent invocations (cron firing on top
of itself, or a human running `bat-detect` simultaneously) exit 0 as
no-ops — no email spam, no JSON sidecar corruption. Total wall-clock
is ~5 min, dominated by `bat-refresh`.

The downstream `battery-workbench-app` reads `results/inference/latest`
through an mtime-aware loader, so new predictions are visible on the
next page load — no app restart needed.

New cells without `dqdv_v1` / `dop_peak_theta` features get
`imputed_v1_dop=1` in the output (median-imputed); the workbench-app
surfaces this flag so operators know to refresh the v1/dop
investigation parquets in `ml_label_preprocess/feature_candidates/`.

This cron assumes raw parquets are kept fresh elsewhere (Chrono's
"Refresh DB" button or a separate `raw-sync` cron on the toolkit's
recommended ~12h cadence). It does NOT pull new cells from the lab
Postgres DB.

## Data source

Reads `ml_label_preprocess/datasets/{db_version}_b{baseline_cycle}/`.
Three columns drive the new targets:
- `label_n{N}` — binary classification (pass/bad)
- `last_fade_cycle` — regression target (cycle life)
- `(status, last_fade_cycle, n_regular)` — survival (event, time) pair

## Layout

See [INDEX.md](INDEX.md) for the live file/phase inventory, and
[../cell_classifier_regression_survival_roadmap.md](../cell_classifier_regression_survival_roadmap.md)
for the technical roadmap.

## Operating rules

This package follows five inviolable rules:

1. **No existing scripts touched** — `cell_classifier/`, `ml_label_preprocess/`, and root files are read-only.
2. **All new work in `cell_lifetime/`** — no leakage outside this directory.
3. **Automated execution** — `scripts/run_routine.sh` and `scripts/monday_smoke_real_data.sh` are fully scripted.
4. **Comprehensive logging** — every phase writes `.log`, `.test.xml`, `.summary.md` under `run_logs/`.
5. **Index maintained** — `INDEX.md` is appended by every phase.
