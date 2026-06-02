"""Tests for the daily refresh-inference orchestrator.

Covers:
  1. End-to-end run on a synthetic run dir + manifest → output CSV +
     latest symlink + jsonl audit record with the right keys.
  2. Idempotency: running again immediately (inputs unchanged) skips.
  3. --force overrides the freshness gate.
  4. Touching the cell_features mtime causes a fresh run on the next
     invocation (mtime-based detection works).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
import pytest

pytest.importorskip("sksurv")

from cell_lifetime.data.synthetic import make_synthetic_dataset
from cell_lifetime.models.ebm_classifier import EBMClassifierModel
from cell_lifetime.models.rsf import RSFModel
from cell_lifetime.pipelines.production import DQDV_V1_COLS, DOP_COLS


_EBM_PARAMS = {
    "max_bins": 64,
    "max_interaction_bins": 8,
    "interactions": 0,
    "learning_rate": 0.1,
    "min_samples_leaf": 4,
    "max_leaves": 3,
}

_RSF_PARAMS = {
    "n_estimators": 25,
    "max_depth": 6,
    "min_samples_split": 5,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "low_memory": False,
    "random_state": 0,
}


def _build_synthetic_run(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Build a fake run dir + features/v1/dop parquets ready to score.

    Returns (run_dir, cell_features_path, v1_path, dop_path).
    """
    ds = make_synthetic_dataset(n_faded=40, n_censored=40, seed=0)
    view_c = ds.view_for_task("classification")
    view_s = ds.view_for_task("survival")
    base_cols = list(view_c.X.columns)[:3]
    n_cells = len(view_c.X)

    rng = np.random.default_rng(0)
    extra_c = pd.DataFrame(
        rng.normal(size=(n_cells, len(DQDV_V1_COLS) + len(DOP_COLS))),
        columns=DQDV_V1_COLS + DOP_COLS,
    )
    extra_s = pd.DataFrame(
        rng.normal(size=(len(view_s.X), len(DQDV_V1_COLS) + len(DOP_COLS))),
        columns=DQDV_V1_COLS + DOP_COLS,
    )
    X_train_c = pd.concat(
        [view_c.X[base_cols].reset_index(drop=True), extra_c], axis=1,
    )
    X_train_s = pd.concat(
        [view_s.X[base_cols].reset_index(drop=True), extra_s], axis=1,
    )
    feature_cols = list(X_train_c.columns)
    ebm = EBMClassifierModel(_EBM_PARAMS).fit(X_train_c, view_c.y_class)
    rsf = RSFModel(_RSF_PARAMS).fit(
        X_train_s, time=view_s.time, event=view_s.event,
    )

    run_dir = tmp_path / "run_synthetic"
    run_dir.mkdir()
    models_dir = run_dir / "models_run_synthetic"
    models_dir.mkdir()
    joblib.dump(ebm, models_dir / "ebm_classifier_n300_seed0.joblib")
    joblib.dump(rsf, models_dir / "rsf_seed0.joblib")

    cf = view_c.X[base_cols].copy()
    cf.insert(0, "cell_name", ds.cell_names[:n_cells])
    cf_path = tmp_path / "cell_features.parquet"
    pl.from_pandas(cf).write_parquet(cf_path)

    v1_df = extra_c[DQDV_V1_COLS].copy()
    v1_df.insert(0, "cell_name", ds.cell_names[:n_cells])
    v1_path = tmp_path / "dqdv_v1.parquet"
    pl.from_pandas(v1_df).write_parquet(v1_path)

    dop_df = extra_c[DOP_COLS].copy()
    dop_df.insert(0, "cell_name", ds.cell_names[:n_cells])
    dop_path = tmp_path / "dop_peak_theta.parquet"
    pl.from_pandas(dop_df).write_parquet(dop_path)

    manifest = {
        "schema_version": 1,
        "ensemble_seeds": 1,
        "feature_columns": feature_cols,
        "feature_base": "synthetic",
        "extra_feature_blocks": ["dqdv_v1", "dop_peak_theta"],
        "n_features": len(feature_cols),
        "horizons": [300],
        "rsf_t_cap": float(view_s.time.max()),
        "inputs": {
            "bundle_name": "synthetic",
            "cell_features_path": str(cf_path),
            "dqdv_v1_path": str(v1_path),
            "dop_path": str(dop_path),
        },
        "models": [
            {"head": "ebm_classifier_n300", "horizon": 300, "seed": 0,
             "path": "ebm_classifier_n300_seed0.joblib"},
            {"head": "rsf", "horizon": None, "seed": 0,
             "path": "rsf_seed0.joblib"},
        ],
    }
    (models_dir / "predict_manifest.json").write_text(json.dumps(manifest))

    return run_dir, cf_path, v1_path, dop_path


@pytest.fixture
def patched_resolver(monkeypatch):
    """Patch the bundle resolver so refresh-inference reads the test's cf."""
    holder: dict[str, Path] = {}

    def fake_resolve(db_version: str, baseline_cycle: int) -> Path:
        return holder["cf_path"]

    from cell_lifetime.pipelines import refresh_inference as ri
    monkeypatch.setattr(ri, "_resolve_fresh_cell_features", fake_resolve)
    return holder


def test_refresh_inference_first_run(tmp_path: Path, patched_resolver) -> None:
    """First run: writes CSV, creates latest symlink, appends jsonl."""
    run_dir, cf_path, _, _ = _build_synthetic_run(tmp_path)
    patched_resolver["cf_path"] = cf_path
    output_dir = tmp_path / "inference"

    from cell_lifetime.pipelines.refresh_inference import run_refresh_inference
    summary = run_refresh_inference(
        run_dir=run_dir, output_dir=output_dir,
    )
    assert summary["skipped"] is False
    assert summary["n_cells"] > 0
    assert (output_dir / "latest").is_symlink()

    target = (output_dir / "latest").resolve()
    assert target.exists()
    assert target.name.startswith("predict_") and target.name.endswith(".csv")
    df = pd.read_csv(target)
    assert "imputed_v1_dop" in df.columns
    # All cells have complete v1/dop in this fixture → flag is all zero.
    assert (df["imputed_v1_dop"] == 0).all()

    audit = output_dir / "refresh_inference_runs.jsonl"
    assert audit.exists()
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(records) == 1
    rec = records[0]
    for key in (
        "ts", "run_dir", "inputs", "out_csv", "n_cells",
        "ensemble_seeds", "horizons", "pass_rates",
        "n_imputed_v1_dop", "elapsed_s", "skipped",
    ):
        assert key in rec, f"audit record missing key {key!r}"
    assert rec["skipped"] is False


def test_refresh_inference_skips_when_fresh(
    tmp_path: Path, patched_resolver,
) -> None:
    """Second run immediately after: nothing changed → skip."""
    run_dir, cf_path, _, _ = _build_synthetic_run(tmp_path)
    patched_resolver["cf_path"] = cf_path
    output_dir = tmp_path / "inference"

    from cell_lifetime.pipelines.refresh_inference import run_refresh_inference
    run_refresh_inference(run_dir=run_dir, output_dir=output_dir)
    first_target = (output_dir / "latest").resolve()

    summary = run_refresh_inference(run_dir=run_dir, output_dir=output_dir)
    assert summary["skipped"] is True

    # Symlink still points at the same CSV — no new file written.
    second_target = (output_dir / "latest").resolve()
    assert second_target == first_target

    # Audit log has two records, the second flagged skipped.
    audit = output_dir / "refresh_inference_runs.jsonl"
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["skipped"] is False
    assert records[1]["skipped"] is True


def test_refresh_inference_force(tmp_path: Path, patched_resolver) -> None:
    """--force bypasses the freshness gate even when inputs are unchanged.

    The output filename uses minute-precision timestamps, so within the
    same minute the second --force run overwrites the same file. We
    therefore verify forced re-execution via the audit log: both
    records should have ``skipped=False``.
    """
    run_dir, cf_path, _, _ = _build_synthetic_run(tmp_path)
    patched_resolver["cf_path"] = cf_path
    output_dir = tmp_path / "inference"

    from cell_lifetime.pipelines.refresh_inference import run_refresh_inference
    run_refresh_inference(run_dir=run_dir, output_dir=output_dir)
    summary = run_refresh_inference(
        run_dir=run_dir, output_dir=output_dir, force=True,
    )
    assert summary["skipped"] is False

    audit = output_dir / "refresh_inference_runs.jsonl"
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(records) == 2
    assert all(r["skipped"] is False for r in records), (
        f"--force should re-execute, but audit has skip={[r['skipped'] for r in records]}"
    )


def test_refresh_inference_detects_input_mtime_bump(
    tmp_path: Path, patched_resolver,
) -> None:
    """Touching the cell_features parquet flips the freshness gate."""
    run_dir, cf_path, _, _ = _build_synthetic_run(tmp_path)
    patched_resolver["cf_path"] = cf_path
    output_dir = tmp_path / "inference"

    from cell_lifetime.pipelines.refresh_inference import run_refresh_inference
    run_refresh_inference(run_dir=run_dir, output_dir=output_dir)

    import time as _time
    _time.sleep(1.1)
    # Bump cell_features mtime to "now" so it's newer than latest.
    now = _time.time()
    os.utime(cf_path, (now, now))

    summary = run_refresh_inference(run_dir=run_dir, output_dir=output_dir)
    assert summary["skipped"] is False, (
        "input parquet mtime newer than latest → should NOT skip"
    )


def test_refresh_inference_dry_run(tmp_path: Path, patched_resolver) -> None:
    """--dry-run logs intent but writes nothing."""
    run_dir, cf_path, _, _ = _build_synthetic_run(tmp_path)
    patched_resolver["cf_path"] = cf_path
    output_dir = tmp_path / "inference"

    from cell_lifetime.pipelines.refresh_inference import run_refresh_inference
    summary = run_refresh_inference(
        run_dir=run_dir, output_dir=output_dir, dry_run=True,
    )
    assert summary.get("dry_run") is True
    # No CSV, no symlink, no jsonl.
    assert not (output_dir / "latest").exists()
    assert not list(output_dir.glob("predict_*.csv"))
    assert not (output_dir / "refresh_inference_runs.jsonl").exists()
