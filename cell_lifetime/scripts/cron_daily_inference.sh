#!/usr/bin/env bash
# cron_daily_inference.sh — refresh the daily inference output.
#
# Designed to be cron-invoked. Four-step pipeline, all idempotent
# and safe to re-run:
#
#   1. ``bat-refresh`` (toolkit) re-runs normalize + detect +
#      build-registry from raw parquets. Self-heals the case where
#      someone ran ``bat-detect`` on a single cell without a
#      follow-up ``bat-build-registry`` — without this step the
#      next step crashes (we hit this on AR4853 on 2026-06-02).
#      ~4 min on the current 483-cell cohort. Writes its own audit
#      record to ``data/A2.2/annotations/refresh_runs.jsonl``.
#   2. ``preprocess.py --features --all`` rebuilds the
#      ``cell_features.parquet`` bundle from the now-fresh registry.
#      NOTE ``--all`` means "run BOTH pipelines" (labels + features),
#      not "all cells" -- so ``--features`` is redundant here and this
#      line also rebuilds ``cell_labels.parquet``. That is wanted; the
#      flags just read misleadingly. ~10 min for 1103 cells.
#      This step has NO caching and NO skip-unchanged: features.py
#      loops every annotation JSON and recomputes from scratch (3 KWW
#      fits per cell), and ``dataset_dir_for()`` mints a fresh
#      timestamped snapshot dir on every process start with
#      ``promote_to_latest()`` repointing ``_latest`` unconditionally.
#      An earlier version of this comment claimed it "bumps mtime only
#      if cells actually changed" -- it does not, and the 100+ snapshot
#      dirs under ``datasets/A2.2_b1/`` are the evidence. Freshness
#      gating happens in step 3, not here.
#   3. ``cell-lifetime refresh-inference`` re-scores cells against
#      the persisted ensemble and atomically swaps
#      ``results/inference/latest``. Has its own freshness gate, so
#      this exits in ~50 ms when nothing upstream has changed.
#   4. ``restart_workbench_app.sh`` (in battery-workbench-app-deploy)
#      cancels and resubmits the prod Dash app's SLURM job. Required
#      because the app snapshots the cell list into ``app.layout`` at
#      process start and never re-globs — without this, cells added to
#      the cohort after launch stay invisible in every dropdown no
#      matter how fresh the registry is. Diagnosed 2026-09-03 on a
#      43-day-old job serving 1181 of 1194 cells. Deliberately last, so
#      the app boots against the registry + inference output that
#      steps 1-3 just committed. Costs ~30-60 s of downtime on :8077.
#
# An exclusive ``flock -n`` guard makes the cron a no-op when a
# previous run (or a manual operator running ``bat-detect``) is
# still working — the toolkit CLIs have no built-in locking, so
# without this two overlapping writers could corrupt the per-cell
# JSON sidecars. Contention exits 0 (not failure) so cron doesn't
# email an error report on a benign overlap.
#
# Logs to ``run_logs/cron/refresh_<ts>.log``. Logs stdout + stderr
# from all four steps; bat-refresh and the predict pipeline also
# write their own detailed logs (see paths above).
#
# Recommended crontab entry (04:00 daily; assumes raw parquets are
# kept fresh elsewhere — Chrono's "Refresh DB" button or a separate
# ``raw-sync`` cron on the toolkit's recommended ~12h cadence):
#
#     0 4 * * * /mnt/data/mliao/battery-ml-workbench/new_5cycle_ml/cell_lifetime/scripts/cron_daily_inference.sh
#
# To watch the latest run live, ``tail -F run_logs/cron/refresh_*.log``.

set -euo pipefail

ML_ROOT="/mnt/data/mliao/battery-ml-workbench/new_5cycle_ml"
LOG_DIR="$ML_ROOT/cell_lifetime/run_logs/cron"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M)
LOG="$LOG_DIR/refresh_$TS.log"
LOCK="/tmp/cron_daily_inference.lock"
RESTART_APP="/mnt/data/mliao/battery-ml-workbench/battery-workbench-app-deploy/restart_workbench_app.sh"

# Exclusive non-blocking lock. Held for the lifetime of this shell;
# released on exit (normal or error). Exit 0 on contention so cron
# treats it as a successful no-op rather than a failure.
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) another refresh is in progress; exiting" \
    | tee -a "$LOG" >&2
  exit 0
fi

# The pipeline crosses two conda envs:
#   - ``eis``         hosts the toolkit (bat-refresh) + ml_label_preprocess
#                     (preprocess.py and its polars/pyarrow deps).
#   - ``mldashboard`` hosts cell-lifetime (sksurv + interpret + the
#                     installed `cell-lifetime` console_script).
# We activate the right env for each step rather than installing the
# CLIs cross-env, to keep ``conda env list`` clean and let each
# project evolve its deps independently.
# shellcheck disable=SC1091
source /home/mliao/miniconda3/etc/profile.d/conda.sh

{
  echo "=== $(date -Is) starting daily inference refresh ==="
  conda activate eis

  echo "--- step 1: bat-refresh (normalize + detect + build-registry) ---"
  bat-refresh
  echo "--- step 2: rebuild cell_features bundle ---"
  python "$ML_ROOT/ml_label_preprocess/preprocess.py" --features --all

  conda deactivate
  conda activate mldashboard

  echo "--- step 3: refresh inference ---"
  cell-lifetime refresh-inference

  # Step 4 runs outside the conda envs above — it only needs
  # scancel/sbatch/curl. Kept last so the app picks up everything
  # steps 1-3 wrote. `set -e` propagates a restart failure to cron,
  # which is intended: a dead :8077 must not look like a clean run.
  echo "--- step 4: restart prod workbench app (:8077) ---"
  "$RESTART_APP"
  echo "=== $(date -Is) done ==="
} >> "$LOG" 2>&1
