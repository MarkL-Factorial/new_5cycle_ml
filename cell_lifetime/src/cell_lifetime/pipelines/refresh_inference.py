"""Daily inference orchestrator.

Cron-callable wrapper around ``run_predict``. Compared to
``cell-lifetime predict`` (which is a one-shot operator command),
this command is the one that should be wired into automated
schedules. Differences from the bare ``predict``:

  * **Freshness gate.** Compares input parquet mtimes to the current
    ``results/inference/latest`` symlink mtime; skips re-scoring
    when nothing has changed upstream. Re-running daily is therefore
    cheap.
  * **Fresh input resolution.** Reads ``cell_features.parquet`` from
    ``ml_label_preprocess/datasets/{db_version}_b{baseline}/_latest/``
    rather than the manifest's pinned path. The manifest pins paths
    for *reproducibility* of the training run; for daily *inference*
    we want the freshest features, which is whatever ``_latest``
    currently points to.
  * **Stable output location.** Writes
    ``results/inference/predict_<ts>.csv`` and atomically swaps
    ``results/inference/latest`` to point at it. The downstream
    workbench-app reads through that symlink with mtime-based cache
    invalidation, so a new run is visible on the next page load
    without an app restart.
  * **Audit log.** Appends one record per invocation to
    ``results/inference/refresh_inference_runs.jsonl`` — mirrors the
    toolkit's ``data/A2.2/annotations/refresh_runs.jsonl`` so the
    operator can grep for "when did inference last update which
    cells?" without restoring from logs.

The v1 (``dqdv_v1``) and ``dop_peak_theta`` parquets are still read
from the manifest paths — those features are manually curated and
don't have an ``_latest`` symlink yet. New cells absent from them
get ``imputed_v1_dop=1`` (handled inside ``run_predict``).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from cell_lifetime.pipelines.predict import _resolve_models_dir, run_predict
from cell_lifetime.utils import swap_symlink

log = logging.getLogger(__name__)


def _cell_lifetime_root() -> Path:
    """Project root: refresh_inference.py is at src/cell_lifetime/pipelines/."""
    return Path(__file__).resolve().parents[3]


def _resolve_default_run_dir() -> Path:
    return _cell_lifetime_root() / "results" / "run" / "latest"


def _resolve_default_output_dir() -> Path:
    return _cell_lifetime_root() / "results" / "inference"


def _resolve_fresh_cell_features(
    db_version: str, baseline_cycle: int,
) -> Path:
    """Find the latest cell_features.parquet from ml_label_preprocess.

    Defers to the same bundle resolver production.py uses, so the
    rules are identical (``_latest`` symlink if complete, else most
    recent timestamped snapshot).
    """
    from cell_classifier.data.loader import _resolve_bundle_dir
    from cell_lifetime.data.loader import _resolve_preprocess_root

    bundle = _resolve_bundle_dir(
        _resolve_preprocess_root(None), db_version, baseline_cycle, None,
    )
    return bundle / "cell_features.parquet"


def _safe_mtime(p: Path) -> float:
    """``stat().st_mtime`` that returns 0.0 if the path doesn't exist."""
    try:
        return p.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def _is_fresh(
    output_dir: Path, input_paths: dict[str, Path],
) -> tuple[bool, float, dict[str, float]]:
    """Return (fresh, latest_out_mtime, per_input_mtimes).

    "fresh" means: ``results/inference/latest`` exists AND all input
    parquet mtimes are <= the symlink target's mtime. The symlink
    target (resolved through ``Path.resolve``) is the actual CSV;
    we ``stat`` that, not the symlink itself.
    """
    latest = output_dir / "latest"
    if not latest.is_symlink() and not latest.exists():
        return False, 0.0, {k: _safe_mtime(p) for k, p in input_paths.items()}
    try:
        out_mtime = latest.resolve(strict=True).stat().st_mtime
    except (FileNotFoundError, OSError):
        return False, 0.0, {k: _safe_mtime(p) for k, p in input_paths.items()}

    per_in = {k: _safe_mtime(p) for k, p in input_paths.items()}
    newest_in = max(per_in.values()) if per_in else 0.0
    return newest_in <= out_mtime, out_mtime, per_in


def run_refresh_inference(
    *,
    run_dir: Path | None = None,
    output_dir: Path | None = None,
    db_version: str = "A2.2",
    baseline_cycle: int = 1,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotent daily refresh. See module docstring."""
    run_dir = Path(run_dir or _resolve_default_run_dir()).resolve()
    output_dir = Path(output_dir or _resolve_default_output_dir()).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"run_dir {run_dir} does not exist. "
            f"Run `cell-lifetime production` first to create one."
        )

    # Read manifest so we know where the v1/dop parquets are pinned.
    models_dir = _resolve_models_dir(run_dir)
    manifest = json.loads((models_dir / "predict_manifest.json").read_text())

    # Resolve fresh inputs. cell_features comes from ml_label_preprocess
    # _latest; v1/dop come from the manifest (manual curation).
    fresh_cf = _resolve_fresh_cell_features(db_version, baseline_cycle)
    v1_path = Path(manifest["inputs"]["dqdv_v1_path"])
    dop_path = Path(manifest["inputs"]["dop_path"])
    input_paths = {
        "cell_features": fresh_cf,
        "dqdv_v1": v1_path,
        "dop": dop_path,
    }

    # Freshness gate
    fresh, out_mtime, per_in_mtime = _is_fresh(output_dir, input_paths)
    skip = fresh and not force
    now_str = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    audit_path = output_dir / "refresh_inference_runs.jsonl"

    if skip:
        record = {
            "ts": now_str,
            "run_dir": str(run_dir),
            "inputs": {
                k: {"path": str(p), "mtime": per_in_mtime[k]}
                for k, p in input_paths.items()
            },
            "out_latest_mtime": out_mtime,
            "skipped": True,
            "reason": "no input newer than results/inference/latest",
        }
        if not dry_run:
            with audit_path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
        msg = (
            f"refresh-inference SKIP: inputs not newer than "
            f"{output_dir / 'latest'} (out_mtime={out_mtime:.0f})"
        )
        log.info(msg)
        print(msg, file=sys.stderr)
        return {"skipped": True, "out_dir": str(output_dir)}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_csv = output_dir / f"predict_{timestamp}.csv"

    if dry_run:
        msg = (
            f"refresh-inference DRY-RUN: would run predict and write "
            f"{out_csv} (run_dir={run_dir}, fresh_cf={fresh_cf})"
        )
        log.info(msg)
        print(msg, file=sys.stderr)
        return {"dry_run": True, "would_write": str(out_csv)}

    t0 = _safe_mtime(audit_path)  # cheap timer base — used in elapsed
    elapsed_start = datetime.now()
    summary = run_predict(
        run_dir=run_dir,
        out_csv=out_csv,
        cell_features_path=fresh_cf,
        dqdv_path=v1_path,
        dop_path=dop_path,
    )
    elapsed_s = (datetime.now() - elapsed_start).total_seconds()

    swap_symlink(output_dir / "latest", out_csv.name)

    # Count flagged cells for the audit log.
    import pandas as pd
    n_imputed = int(pd.read_csv(out_csv, usecols=["imputed_v1_dop"])
                      ["imputed_v1_dop"].sum())

    record = {
        "ts": now_str,
        "run_dir": str(run_dir),
        "inputs": {
            k: {"path": str(p), "mtime": per_in_mtime[k]}
            for k, p in input_paths.items()
        },
        "out_csv": out_csv.name,
        "out_latest_mtime": out_mtime,
        "n_cells": summary["n_cells"],
        "ensemble_seeds": summary["ensemble_seeds"],
        "horizons": summary["horizons"],
        "pass_rates": summary["pass_rates"],
        "n_imputed_v1_dop": n_imputed,
        "elapsed_s": elapsed_s,
        "skipped": False,
    }
    with audit_path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")

    msg = (
        f"refresh-inference DONE: {out_csv.name} "
        f"({summary['n_cells']} cells, {n_imputed} imputed_v1_dop=1, "
        f"{elapsed_s:.1f}s)"
    )
    log.info(msg)
    print(msg, file=sys.stderr)
    return {**summary, "skipped": False, "out_csv": str(out_csv),
            "n_imputed_v1_dop": n_imputed, "elapsed_s": elapsed_s}
