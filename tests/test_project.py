"""Comprehensive Pytest Verification Suite for CSI_7_DEL Deep Learning Project.

Tests:
1. Reproducibility: SEED=42 deterministic PyTorch initialization & forward pass.
2. Data Hygiene: Zero data leakage (Train-only scaler fit) & Magnus 0%-RH sensor repair.
3. Domain Gate: Functioning Day == 'No' deterministically outputs 0 rentals.
4. Reporting Standards: Every PNG in outputs/figures/ is 300 DPI; metrics exist in CSV/JSON.
5. Stage 6 Flask Deployment: UI route, /api/health, /api/predict, validation 400s, & 72h batch API.
"""

from __future__ import annotations

import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app.app import create_app
from src.config import (
    FIGURES_DIR,
    FIGURE_DPI,
    GLOBAL_SEED,
    METRICS_DIR,
    MODELS_DIR,
    RAW_DATA_PATH,
)
from src.eda import load_raw_dataset
from src.models import build_model_by_name
from src.preprocessing import (
    CONTINUOUS_FEATURES,
    assign_chronological_block_splits,
    engineer_features_from_clean_df,
)
from src.utils import set_all_seeds


def test_source_of_truth_dataset_integrity() -> None:
    """Confirm raw SeoulBikeData.csv dimensions, columns, and zero explicit nulls."""
    assert RAW_DATA_PATH.exists(), "inputs/SeoulBikeData.csv must exist"
    df = load_raw_dataset()
    assert len(df) == 8760
    assert int(df["rented_bike_count"].isna().sum()) == 0
    # Verify exact domain structural zero equivalence
    closed = df[df["functioning_day"] == "No"]
    active = df[df["functioning_day"] == "Yes"]
    assert len(closed) == 295
    assert int(closed["rented_bike_count"].max()) == 0
    assert int((active["rented_bike_count"] == 0).sum()) == 0


def test_magnus_sensor_repair_and_vif_reduction() -> None:
    """Confirm all 17 Humidity=0% sensor dropouts are repaired to physical bounds."""
    df_raw = load_raw_dataset()
    assert int((df_raw["humidity_pct"] == 0).sum()) == 17

    df_clean = engineer_features_from_clean_df(df_raw)
    assert int((df_clean["humidity_pct"] <= 0).sum()) == 0
    assert int(df_clean["humidity_imputed_flag"].sum()) == 17

    vif_df = pd.read_csv(METRICS_DIR / "post_engineering_vif.csv")
    assert float(vif_df["post_engineering_vif"].max()) < 5.0


def test_strict_no_data_leakage_scaler() -> None:
    """Prove saved StandardScaler mean matches Train split exclusively, not full dataset."""
    df = assign_chronological_block_splits(
        engineer_features_from_clean_df(load_raw_dataset())
    )
    train_means = df.loc[df["split"] == "train", CONTINUOUS_FEATURES].mean().to_numpy()
    full_means = df[CONTINUOUS_FEATURES].mean().to_numpy()

    saved = joblib.load(MODELS_DIR / "preprocessor.joblib")
    scaler_means = saved["preprocessor"].named_transformers_["num"].mean_

    np.testing.assert_allclose(scaler_means, train_means, rtol=1e-5, atol=1e-6)
    assert not np.allclose(scaler_means, full_means, atol=1e-4)


def test_pytorch_seed_42_determinism() -> None:
    """Verify two seeded model instantiations and forward passes are bit-identical."""
    x_dummy = torch.randn(8, 24, 33)

    set_all_seeds(GLOBAL_SEED)
    m1 = build_model_by_name("CNNLSTMAttention", input_dim=33)
    m1.eval()
    y1, a1 = m1.forward_with_attention(x_dummy)

    set_all_seeds(GLOBAL_SEED)
    m2 = build_model_by_name("CNNLSTMAttention", input_dim=33)
    m2.eval()
    y2, a2 = m2.forward_with_attention(x_dummy)

    assert torch.equal(y1, y2)
    assert torch.equal(a1, a2)
    # Attention weights across 24 timesteps must sum to 1.0
    np.testing.assert_allclose(a1.detach().numpy().sum(axis=1), np.ones(8), atol=1e-5)


def test_all_figures_exist_at_300_dpi() -> None:
    """Verify every figure in outputs/figures/ is a valid 300-DPI PNG."""
    png_files = sorted(FIGURES_DIR.glob("fig*.png"))
    assert len(png_files) >= 13, f"Expected at least 13 figures, found {len(png_files)}"

    for png in png_files:
        with Image.open(png) as img:
            dpi = img.info.get("dpi", (0, 0))
            assert round(dpi[0]) == FIGURE_DPI and round(dpi[1]) == FIGURE_DPI, (
                f"{png.name} has DPI {dpi}, expected ({FIGURE_DPI}, {FIGURE_DPI})"
            )
            assert img.width >= 1500 and img.height >= 900, f"{png.name} dimensions too small"


def test_metrics_and_checkpoints_completeness() -> None:
    """Ensure all required CSV/JSON tables and PyTorch .pt checkpoints exist."""
    required_metrics = [
        "data_summary_statistics.csv",
        "data_quality_audit.json",
        "split_verification_summary.csv",
        "post_engineering_vif.csv",
        "training_histories.json",
        "ablation_results.csv",
        "model_comparison_test_ci.csv",
        "slice_error_analysis.csv",
        "operational_latency_profile.csv",
        "shap_feature_importance.csv",
        "temporal_attention_profile.csv",
    ]
    for fname in required_metrics:
        assert (METRICS_DIR / fname).exists(), f"Missing metric artifact: {fname}"

    comp = pd.read_csv(METRICS_DIR / "model_comparison_test_ci.csv")
    best_r2 = float(comp["test_r2"].max())
    assert best_r2 > 0.80, f"Expected strong Test R2 > 0.80, got {best_r2}"

    for ckpt in ("deep_mlp.pt", "tabular_resnet.pt", "stacked_lstm.pt", "cnn_lstm_attention.pt"):
        assert (MODELS_DIR / ckpt).exists(), f"Missing PyTorch checkpoint: {ckpt}"


@pytest.fixture(scope="module")
def flask_client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_flask_endpoints_and_validation(flask_client) -> None:
    """Verify Flask dashboard HTML, health endpoint, single prediction, zero gate, and batch API."""
    # 1. Dashboard HTML
    resp_home = flask_client.get("/")
    assert resp_home.status_code == 200
    assert b"Seoul Public Bike" in resp_home.data

    # 2. Health check
    resp_health = flask_client.get("/api/health")
    assert resp_health.status_code == 200
    health_json = json.loads(resp_health.data)
    assert health_json["status"] == "ok"
    assert health_json["seed"] == GLOBAL_SEED

    # 3. Valid active evening peak prediction
    valid_payload = {
        "date": "2018-10-15",
        "hour": 18,
        "temperature_c": 17.5,
        "humidity_pct": 50,
        "wind_speed_ms": 1.5,
        "visibility_10m": 1950,
        "dew_point_c": 7.0,
        "solar_radiation_mj": 0.1,
        "rainfall_mm": 0.0,
        "snowfall_cm": 0.0,
        "seasons": "Autumn",
        "holiday": "No Holiday",
        "functioning_day": "Yes",
    }
    resp_pred = flask_client.post("/api/predict", json=valid_payload)
    assert resp_pred.status_code == 200
    pred_data = json.loads(resp_pred.data)
    assert pred_data["predicted_bikes"] > 500
    assert pred_data["interval_90"][0] <= pred_data["predicted_bikes"] <= pred_data["interval_90"][1]

    # 4. Non-functioning maintenance day -> deterministic 0 rentals
    closed_payload = dict(valid_payload, functioning_day="No")
    resp_closed = flask_client.post("/api/predict", json=closed_payload)
    assert resp_closed.status_code == 200
    closed_data = json.loads(resp_closed.data)
    assert closed_data["predicted_bikes"] == 0
    assert closed_data["rebalancing"]["tier_code"] == "TIER_0_CLOSED"

    # 5. Zero-humidity sensor glitch auto-repair in production API
    zero_rh_payload = dict(valid_payload, humidity_pct=0)
    resp_zrh = flask_client.post("/api/predict", json=zero_rh_payload)
    assert resp_zrh.status_code == 200
    zrh_data = json.loads(resp_zrh.data)
    assert zrh_data["humidity_sensor_repaired"] is True
    assert zrh_data["effective_humidity_pct"] > 20.0

    # 6. Out-of-range hour returns HTTP 400
    bad_payload = dict(valid_payload, hour=29)
    resp_bad = flask_client.post("/api/predict", json=bad_payload)
    assert resp_bad.status_code == 400

    # 7. Batch 72h sequence endpoint (CNNLSTMAttention)
    resp_batch = flask_client.post("/api/predict_batch", json={"use_sample_72h": True})
    assert resp_batch.status_code == 200
    batch_data = json.loads(resp_batch.data)
    assert batch_data["summary"]["row_count"] == 72
    assert len(batch_data["records"]) == 72

    # 8. Custom uploaded CSV multipart endpoint
    sample_bytes = (MODELS_DIR / "sample_test_72h.csv").read_bytes()
    resp_upload = flask_client.post(
        "/api/predict_batch",
        data={"file": (io.BytesIO(sample_bytes), "test_slice.csv")},
        content_type="multipart/form-data",
    )
    assert resp_upload.status_code == 200
