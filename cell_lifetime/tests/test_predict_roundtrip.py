"""Persistence + predict-pipeline tests.

Covers:
  1. EBMClassifierModel fit -> joblib.dump -> joblib.load -> predict_proba
     is bit-identical (model state survives the roundtrip).
  2. RSFModel fit -> joblib.dump -> joblib.load -> predict +
     predict_survival_curve are bit-identical.
  3. run_predict integration: build a synthetic run dir with persisted
     EBM + RSF + manifest, score a fake cell_features.parquet, assert
     the output CSV has the expected schema and row count.
"""

from __future__ import annotations

import json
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
}


def test_ebm_joblib_roundtrip(tmp_path: Path) -> None:
    ds = make_synthetic_dataset(n_faded=30, n_censored=30, seed=0)
    view = ds.view_for_task("classification")
    model = EBMClassifierModel(_EBM_PARAMS).fit(view.X, view.y_class)
    proba_before = model.predict_proba(view.X)

    dump_path = tmp_path / "ebm.joblib"
    joblib.dump(model, dump_path)
    loaded = joblib.load(dump_path)
    proba_after = loaded.predict_proba(view.X)

    np.testing.assert_array_equal(proba_before, proba_after)


def test_rsf_joblib_roundtrip(tmp_path: Path) -> None:
    ds = make_synthetic_dataset(n_faded=40, n_censored=40, seed=0)
    view = ds.view_for_task("survival")
    model = RSFModel({**_RSF_PARAMS, "low_memory": False, "random_state": 0}).fit(
        view.X, time=view.time, event=view.event,
    )
    risk_before = model.predict(view.X)
    sfs_before = model.predict_survival_curve(view.X)

    dump_path = tmp_path / "rsf.joblib"
    joblib.dump(model, dump_path)
    loaded = joblib.load(dump_path)
    risk_after = loaded.predict(view.X)
    sfs_after = loaded.predict_survival_curve(view.X)

    # RSF parallel n_jobs=10 introduces floating-point dust (~1e-14) on
    # the reduce step. Roundtrip must match within numerical tolerance,
    # not bit-identically.
    np.testing.assert_allclose(risk_before, risk_after, atol=1e-12)
    assert len(sfs_before) == len(sfs_after)
    for sf_b, sf_a in zip(sfs_before, sfs_after):
        np.testing.assert_array_equal(sf_b.x, sf_a.x)
        np.testing.assert_allclose(sf_b.y, sf_a.y, atol=1e-12)


def test_predict_pipeline_smoke(tmp_path: Path) -> None:
    """Build a fake run dir + manifest, score the synthetic features, check schema."""
    ds = make_synthetic_dataset(n_faded=40, n_censored=40, seed=0)
    view_c = ds.view_for_task("classification")
    view_s = ds.view_for_task("survival")
    feature_cols = list(view_c.X.columns)
    n_cells = len(view_c.X)

    ebm = EBMClassifierModel(_EBM_PARAMS).fit(view_c.X, view_c.y_class)
    rsf = RSFModel({**_RSF_PARAMS, "low_memory": False, "random_state": 0}).fit(
        view_s.X, time=view_s.time, event=view_s.event,
    )

    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()
    models_dir = run_dir / "models_fake_run"
    models_dir.mkdir()
    joblib.dump(ebm, models_dir / "ebm_classifier_n300_seed0.joblib")
    joblib.dump(rsf, models_dir / "rsf_seed0.joblib")

    cf = view_c.X.copy()
    cf.insert(0, "cell_name", ds.cell_names[:n_cells])
    cf_path = tmp_path / "cell_features.parquet"
    pl.from_pandas(cf).write_parquet(cf_path)

    manifest = {
        "schema_version": 1,
        "ensemble_seeds": 1,
        "feature_columns": feature_cols,
        "feature_base": "synthetic",
        "extra_feature_blocks": [],
        "n_features": len(feature_cols),
        "horizons": [300],
        "rsf_t_cap": float(view_s.time.max()),
        "inputs": {
            "bundle_name": "synthetic",
            "cell_features_path": str(cf_path),
            "dqdv_v1_path": "",
            "dop_path": "",
        },
        "models": [
            {"head": "ebm_classifier_n300", "horizon": 300, "seed": 0,
             "path": "ebm_classifier_n300_seed0.joblib"},
            {"head": "rsf", "horizon": None, "seed": 0, "path": "rsf_seed0.joblib"},
        ],
    }
    (models_dir / "predict_manifest.json").write_text(json.dumps(manifest))

    from cell_lifetime.pipelines.predict import run_predict
    out_csv = tmp_path / "predictions.csv"
    summary = run_predict(run_dir=run_dir, out_csv=out_csv)

    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == n_cells
    for col in ("cell_name", "imputed_v1_dop", "prob_pass_n300", "prob_pass_n300_std",
                "pred_pass_n300", "rsf_median_cycle", "rsf_median_cycle_std"):
        assert col in df.columns, f"missing {col}"
    # No v1/dop blocks in this manifest → flag must be 0 for every row.
    assert (df["imputed_v1_dop"] == 0).all()
    assert summary["n_cells"] == n_cells
    assert summary["horizons"] == [300]
    assert 0.0 <= summary["pass_rates"][300] <= 1.0

    # Direct sanity: predict.py output must match raw model output on the
    # same X (no v1/dop join in this test → X is just the 12-col view).
    direct_proba = ebm.predict_proba(view_c.X)[:, 1]
    np.testing.assert_allclose(df["prob_pass_n300"].to_numpy(), direct_proba,
                               atol=1e-12)


def test_join_block_emits_imputed_mask() -> None:
    """Unit-test _join_block's per-cell mask.

    Cells absent from the block, OR present-but-with-NaN, must flip
    the mask True. Complete cells stay False.
    """
    from cell_lifetime.pipelines.production import _join_block

    X_base = pd.DataFrame({"base_col": [1.0, 2.0, 3.0, 4.0, 5.0]})
    names = np.array(["c1", "c2", "c3", "c4", "c5"])
    # c1, c2 complete; c4 present but has NaN in one col; c3, c5 absent.
    block = pd.DataFrame(
        {"x": [10.0, 20.0, float("nan")], "y": [100.0, 200.0, 400.0]},
        index=pd.Index(["c1", "c2", "c4"], name="cell_name"),
    )

    out, missing, mask = _join_block(X_base, names, block, ["x", "y"])

    assert missing == 2  # c3 and c5
    assert mask.tolist() == [False, False, True, True, True]
    # Spot-check the values too
    assert out["x"].iloc[0] == 10.0  # c1
    assert pd.isna(out["x"].iloc[3])  # c4: NaN in x
    assert out["y"].iloc[3] == 400.0  # c4: real value in y
    assert pd.isna(out["x"].iloc[2])  # c3: absent entirely
    assert pd.isna(out["y"].iloc[2])


def test_predict_emits_imputed_v1_dop_for_missing_cells(tmp_path: Path) -> None:
    """End-to-end: cells absent from the v1 or dop block get imputed_v1_dop=1.

    Build a manifest that declares both extra_feature_blocks, write
    v1+dop parquets that cover only the FIRST half of cells, run
    predict, and verify the back half of cells is flagged.
    """
    from cell_lifetime.pipelines.predict import run_predict
    from cell_lifetime.pipelines.production import DQDV_V1_COLS, DOP_COLS

    ds = make_synthetic_dataset(n_faded=40, n_censored=40, seed=0)
    view_c = ds.view_for_task("classification")
    view_s = ds.view_for_task("survival")
    n_cells = len(view_c.X)
    base_cols = list(view_c.X.columns)[:3]  # use first 3 base columns

    # Construct 13-col training matrices for each task view: 3 base
    # + 4 v1 + 6 dop. v1/dop columns are synthetic noise of the right
    # SHAPE so we can train models that "know" all 13 column names.
    # At predict time, missing-cell rows will get NaN-imputed and
    # imputed_v1_dop will flip to 1.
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
    rsf = RSFModel({**_RSF_PARAMS, "low_memory": False, "random_state": 0}).fit(
        X_train_s, time=view_s.time, event=view_s.event,
    )

    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()
    models_dir = run_dir / "models_fake_run"
    models_dir.mkdir()
    joblib.dump(ebm, models_dir / "ebm_classifier_n300_seed0.joblib")
    joblib.dump(rsf, models_dir / "rsf_seed0.joblib")

    # Inputs:
    #   cell_features.parquet  — all 40 cells, base cols only
    #   v1.parquet             — first 30 cells only (last 10 missing)
    #   dop.parquet            — first 25 cells only (last 15 missing)
    # Expected: cells 0..24 → complete; 25..29 → missing dop only;
    #           30..39 → missing both. So imputed_v1_dop is 0 for 0..24
    #           and 1 for 25..39.
    cf = view_c.X[base_cols].copy()
    cf.insert(0, "cell_name", ds.cell_names[:n_cells])
    cf_path = tmp_path / "cell_features.parquet"
    pl.from_pandas(cf).write_parquet(cf_path)

    v1_df = extra_c[DQDV_V1_COLS].iloc[:30].copy()
    v1_df.insert(0, "cell_name", ds.cell_names[:30])
    v1_path = tmp_path / "dqdv_v1.parquet"
    pl.from_pandas(v1_df).write_parquet(v1_path)

    dop_df = extra_c[DOP_COLS].iloc[:25].copy()
    dop_df.insert(0, "cell_name", ds.cell_names[:25])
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

    out_csv = tmp_path / "predictions.csv"
    run_predict(run_dir=run_dir, out_csv=out_csv)

    df = pd.read_csv(out_csv)
    assert "imputed_v1_dop" in df.columns
    flag = df["imputed_v1_dop"].to_numpy()
    # Cells 0..24: complete in both → 0
    assert (flag[:25] == 0).all(), f"first 25 cells should be unflagged: {flag[:25]}"
    # Cells 25..39: missing dop (and 30..39 also missing v1) → 1
    assert (flag[25:] == 1).all(), f"cells 25-39 should be flagged: {flag[25:]}"
