"""Stage 5 (Evaluation): Bootstrap CIs, Slice Error Audits, Operational Latency, & XAI.

Evaluates all 7 trained models (3 classical baselines + 4 PyTorch DL architectures) on the
identical 1,560-row held-out Test set, generating:
- Metrics with 1,000-resample 95% Paired Bootstrap Confidence Intervals
- Operational trade-off benchmarks (parameters, checkpoint KB, CPU latency ms)
- Calibrated 90% Conformal Residual Prediction Intervals (saved to models/model_registry.json)
- Slice-based error audits across Season, Commuter Regime, and Weather Condition
- SHAP attributions (TabularResNet) and 24h Bahdanau Attention Maps (CNNLSTMAttention)
- Publication-ready 300-DPI figures (fig09 through fig13)
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score

from src.config import GLOBAL_SEED, MODELS_DIR, PALETTE, SEASON_ORDER
from src.preprocessing import PreparedDataBundle
from src.utils import (
    configure_academic_plot_style,
    save_figure,
    save_metrics_df,
    save_metrics_json,
    set_all_seeds,
)

MODEL_ORDER: List[str] = [
    "SeasonalNaive",
    "RidgeRegression",
    "HistGradientBoosting",
    "DeepMLP",
    "TabularResNet",
    "StackedLSTM",
    "CNNLSTMAttention",
]

MODEL_DISPLAY: Dict[str, str] = {
    "SeasonalNaive": "Seasonal-Hourly Naive",
    "RidgeRegression": "Ridge Regression (L2)",
    "HistGradientBoosting": "HistGradientBoosting",
    "DeepMLP": "DeepMLP (PyTorch)",
    "TabularResNet": "TabularResNet (PyTorch)",
    "StackedLSTM": "StackedLSTM 24h (PyTorch)",
    "CNNLSTMAttention": "CNN-LSTM-Attention 24h (PyTorch)",
}


def compute_point_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, is_func: np.ndarray
) -> Dict[str, float]:
    """Calculate RMSE, MAE, MedAE, R2 (all hours), plus Active RMSE & sMAPE."""
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(mean_absolute_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    act = is_func > 0.5
    yt_a = y_true[act]
    yp_a = y_pred[act]
    active_rmse = float(np.sqrt(np.mean((yt_a - yp_a) ** 2)))
    smape = float(
        np.mean(200.0 * np.abs(yt_a - yp_a) / (np.abs(yt_a) + np.abs(yp_a) + 1.0))
    )
    return {
        "rmse": rmse,
        "mae": mae,
        "medae": medae,
        "r2": r2,
        "active_rmse": active_rmse,
        "active_smape_pct": smape,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    n_boot: int = 1000,
    seed: int = GLOBAL_SEED,
) -> Tuple[Dict[str, Dict[str, Tuple[float, float]]], Dict[str, float]]:
    """Compute paired 95% bootstrap CIs and paired significance p-values vs best DL model."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_indices = rng.integers(0, n, size=(n_boot, n))

    boot_rmse: Dict[str, np.ndarray] = {}
    boot_mae: Dict[str, np.ndarray] = {}
    boot_r2: Dict[str, np.ndarray] = {}

    yt_samples = y_true[boot_indices]  # (B, N)
    yt_mean = yt_samples.mean(axis=1, keepdims=True)
    ss_tot = np.sum((yt_samples - yt_mean) ** 2, axis=1)

    for m_name, yp in preds_dict.items():
        yp_samples = yp[boot_indices]
        err = yt_samples - yp_samples
        sq_err = err ** 2
        boot_rmse[m_name] = np.sqrt(np.mean(sq_err, axis=1))
        boot_mae[m_name] = np.mean(np.abs(err), axis=1)
        ss_res = np.sum(sq_err, axis=1)
        boot_r2[m_name] = 1.0 - (ss_res / np.maximum(ss_tot, 1e-8))

    cis: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for m_name in preds_dict:
        cis[m_name] = {
            "rmse_ci": (
                float(np.percentile(boot_rmse[m_name], 2.5)),
                float(np.percentile(boot_rmse[m_name], 97.5)),
            ),
            "mae_ci": (
                float(np.percentile(boot_mae[m_name], 2.5)),
                float(np.percentile(boot_mae[m_name], 97.5)),
            ),
            "r2_ci": (
                float(np.percentile(boot_r2[m_name], 2.5)),
                float(np.percentile(boot_r2[m_name], 97.5)),
            ),
        }

    # Find champion DL model by point Test RMSE
    dl_names = ["DeepMLP", "TabularResNet", "StackedLSTM", "CNNLSTMAttention"]
    best_dl = min(
        dl_names,
        key=lambda m: float(np.sqrt(np.mean((y_true - preds_dict[m]) ** 2))),
    )
    p_values_vs_best_dl: Dict[str, float] = {}
    for m_name in preds_dict:
        if m_name == best_dl:
            p_values_vs_best_dl[m_name] = 1.0
        else:
            # One-sided paired bootstrap probability that m_name beats or ties best_dl
            diff = boot_rmse[m_name] - boot_rmse[best_dl]
            p_val = float(np.mean(diff <= 0.0))
            p_values_vs_best_dl[m_name] = round(p_val, 4)

    return cis, p_values_vs_best_dl


def benchmark_inference_latency(
    train_artifacts: Dict[str, Any],
) -> pd.DataFrame:
    """Measure CPU single-sample and 24h-batch latency across all models."""
    bundle: PreparedDataBundle = train_artifacts["bundle"]
    device: torch.device = train_artifacts["device"]
    baselines = train_artifacts["baseline_results"]
    dl_models = train_artifacts["dl_models"]
    dl_meta = train_artifacts["dl_meta"]

    test_idx = bundle.split_indices["test"]
    df_test_1 = bundle.df.iloc[test_idx[:1]]
    x_tab_1 = torch.tensor(bundle.x_all[test_idx[:1]], dtype=torch.float32, device=device)
    x_tab_24 = torch.tensor(bundle.x_all[test_idx[:24]], dtype=torch.float32, device=device)
    x_seq_1 = bundle.sequence_datasets["test"].x_seq[:1].to(device)
    x_seq_24 = bundle.sequence_datasets["test"].x_seq[:24].to(device)

    n_runs = 150
    rows = []

    for m_name in MODEL_ORDER:
        if m_name in baselines:
            est = baselines[m_name]["model"]
            # Warmup & single sample timing
            t0 = time.perf_counter()
            for _ in range(n_runs):
                if m_name == "SeasonalNaive":
                    _ = est.predict(df_test_1)
                else:
                    _ = est.predict(bundle.x_all[test_idx[:1]])
            single_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

            t0 = time.perf_counter()
            for _ in range(n_runs):
                if m_name == "SeasonalNaive":
                    _ = est.predict(bundle.df.iloc[test_idx[:24]])
                else:
                    _ = est.predict(bundle.x_all[test_idx[:24]])
            batch_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

            rows.append(
                {
                    "model": m_name,
                    "display_name": MODEL_DISPLAY[m_name],
                    "family": "Classical Baseline",
                    "parameters": int(bundle.x_all.shape[1] + 1) if m_name == "RidgeRegression" else 0,
                    "checkpoint_size_kb": round(
                        (MODELS_DIR / "baselines.joblib").stat().st_size / 1024.0, 2
                    ),
                    "training_time_sec": baselines[m_name]["training_time_sec"],
                    "single_inference_ms": round(single_ms, 4),
                    "batch24_inference_ms": round(batch_ms, 4),
                }
            )
        else:
            mod = dl_models[m_name]
            mod.eval()
            meta = dl_meta[m_name]
            inp_1 = x_seq_1 if meta["is_sequence"] else x_tab_1
            inp_24 = x_seq_24 if meta["is_sequence"] else x_tab_24
            with torch.no_grad():
                _ = mod(inp_1)
                t0 = time.perf_counter()
                for _ in range(n_runs):
                    _ = mod(inp_1)
                single_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

                t0 = time.perf_counter()
                for _ in range(n_runs):
                    _ = mod(inp_24)
                batch_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

            rows.append(
                {
                    "model": m_name,
                    "display_name": MODEL_DISPLAY[m_name],
                    "family": "PyTorch Sequence DL" if meta["is_sequence"] else "PyTorch Tabular DL",
                    "parameters": meta["parameters"],
                    "checkpoint_size_kb": meta["checkpoint_size_kb"],
                    "training_time_sec": meta["training_time_sec"],
                    "single_inference_ms": round(single_ms, 4),
                    "batch24_inference_ms": round(batch_ms, 4),
                }
            )

    op_df = pd.DataFrame(rows)
    save_metrics_df(op_df, "operational_latency_profile")
    return op_df


def compute_slice_error_analysis(
    df_test: pd.DataFrame,
    test_preds: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Disaggregate Test MAE, RMSE, and Bias across Seasons, Time Regimes, and Weather."""
    df_s = df_test.copy().reset_index(drop=True)
    y_true = df_s["rented_bike_count"].to_numpy(dtype=float)

    # Construct operational time regime slice
    def _time_slice(row: pd.Series) -> str:
        if row["functioning_day"] == "No":
            return "System Closure"
        h = int(row["hour"])
        if row["day_regime"] == "Workday" and h in (7, 8, 9):
            return "Morning Rush (07-09h)"
        if row["day_regime"] == "Workday" and h in (17, 18, 19, 20):
            return "Evening Rush (17-20h)"
        if 10 <= h <= 16:
            return "Midday / Afternoon (10-16h)"
        if h >= 21 or h <= 6:
            return "Night / Early Morning"
        return "Weekend Commute Window"

    def _weather_slice(row: pd.Series) -> str:
        if float(row["snowfall_cm"]) > 0:
            return "Snowing (>0 cm)"
        if float(row["rainfall_mm"]) > 0:
            return "Raining (>0 mm)"
        return "Dry / Clear"

    df_s["operational_slice"] = df_s.apply(_time_slice, axis=1)
    df_s["weather_slice"] = df_s.apply(_weather_slice, axis=1)

    rows = []
    for slice_col in ["seasons", "operational_slice", "weather_slice"]:
        for level, grp in df_s.groupby(slice_col, observed=False):
            if len(grp) == 0:
                continue
            idx = grp.index.to_numpy()
            yt = y_true[idx]
            for m_name in MODEL_ORDER:
                yp = test_preds[m_name][idx]
                rows.append(
                    {
                        "slice_dimension": slice_col,
                        "slice_name": str(level),
                        "sample_count": int(len(idx)),
                        "model": m_name,
                        "mae": round(float(np.mean(np.abs(yt - yp))), 2),
                        "rmse": round(float(np.sqrt(np.mean((yt - yp) ** 2))), 2),
                        "mean_bias": round(float(np.mean(yp - yt)), 2),
                    }
                )
    slice_df = pd.DataFrame(rows)
    save_metrics_df(slice_df, "slice_error_analysis")
    return slice_df


def run_xai_explanations(
    train_artifacts: Dict[str, Any],
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Compute SHAP global/local attributions for TabularResNet and Attention maps for CNN-LSTM-Attn."""
    set_all_seeds(GLOBAL_SEED)
    bundle: PreparedDataBundle = train_artifacts["bundle"]
    device: torch.device = train_artifacts["device"]
    resnet = train_artifacts["dl_models"]["TabularResNet"]
    cnn_attn = train_artifacts["dl_models"]["CNNLSTMAttention"]
    resnet.eval()
    cnn_attn.eval()

    train_idx = bundle.split_indices["train"]
    test_idx = bundle.split_indices["test"]

    # Filter active functioning test rows for meaningful meteorological SHAP attributions
    df_test = bundle.df.iloc[test_idx].reset_index(drop=True)
    active_test_local = np.flatnonzero((df_test["is_functioning"] == 1.0).to_numpy())

    rng = np.random.default_rng(GLOBAL_SEED)
    bg_choices = rng.choice(train_idx, size=100, replace=False)
    explain_local = rng.choice(active_test_local, size=min(180, len(active_test_local)), replace=False)
    explain_global_idx = test_idx[explain_local]

    x_bg = bundle.x_all[bg_choices]
    x_explain = bundle.x_all[explain_global_idx]

    def _resnet_predict_bikes(x_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.tensor(x_np, dtype=torch.float32, device=device)
            z = torch.clamp(resnet(t), min=0.0, max=9.0)
            return torch.expm1(z).cpu().numpy()

    explainer = shap.PermutationExplainer(
        _resnet_predict_bikes, x_bg, seed=GLOBAL_SEED
    )
    shap_exp = explainer(x_explain)
    shap_vals = np.asarray(shap_exp.values)  # (N_exp, D)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_df = (
        pd.DataFrame(
            {
                "feature": bundle.feature_names,
                "mean_abs_shap_bikes": np.round(mean_abs_shap, 3),
                "mean_signed_shap_bikes": np.round(np.mean(shap_vals, axis=0), 3),
            }
        )
        .sort_values("mean_abs_shap_bikes", ascending=False)
        .reset_index(drop=True)
    )
    save_metrics_df(shap_df, "shap_feature_importance")

    # Extract 24-hour Bahdanau Temporal Attention weights on all Test rows
    seq_test_x = bundle.sequence_datasets["test"].x_seq.to(device)
    with torch.no_grad():
        _, attn_weights_t = cnn_attn.forward_with_attention(seq_test_x)
    attn_np = attn_weights_t.cpu().numpy()  # (N_test, 24) corresponding to lags t-23 ... t

    lags = [f"t-{23 - i}" if i < 23 else "t (Current)" for i in range(24)]
    commute_mask = ((df_test["is_morning_rush"] == 1) | (df_test["is_evening_rush"] == 1)).to_numpy()
    rain_mask = (df_test["is_raining"] == 1).to_numpy()
    leisure_mask = (df_test["is_leisure_peak"] == 1).to_numpy()

    attn_rows = []
    for i, lag_label in enumerate(lags):
        attn_rows.append(
            {
                "step_index": i,
                "lag_label": lag_label,
                "hours_before_target": 23 - i,
                "mean_attn_all_test": round(float(attn_np[:, i].mean()), 5),
                "mean_attn_commute_peaks": round(float(attn_np[commute_mask, i].mean()), 5),
                "mean_attn_rain_events": round(float(attn_np[rain_mask, i].mean()), 5)
                if rain_mask.any()
                else 0.0,
                "mean_attn_weekend_leisure": round(float(attn_np[leisure_mask, i].mean()), 5),
            }
        )
    attn_df = pd.DataFrame(attn_rows)
    save_metrics_df(attn_df, "temporal_attention_profile")

    return shap_df, shap_vals, attn_df


def generate_evaluation_figures(
    train_artifacts: Dict[str, Any],
    comp_df: pd.DataFrame,
    op_df: pd.DataFrame,
    slice_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    attn_df: pd.DataFrame,
    champion_model: str,
    q90_interval: float,
) -> None:
    """Render publication-grade 300-DPI evaluation & XAI figures (fig09-fig13)."""
    configure_academic_plot_style()
    bundle: PreparedDataBundle = train_artifacts["bundle"]
    test_idx = bundle.split_indices["test"]
    df_test = bundle.df.iloc[test_idx].copy().reset_index(drop=True)
    y_true = df_test["rented_bike_count"].to_numpy(dtype=float)
    test_preds = {m: train_artifacts["predictions"][m]["test"] for m in MODEL_ORDER}

    # --- Figure 09: Model Comparison with 95% Bootstrap CIs & Latency Trade-off ---
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    comp_sorted = comp_df.sort_values("test_rmse", ascending=False).reset_index(drop=True)

    colors_bar = [
        PALETTE["green"]
        if m == champion_model
        else (PALETTE["blue"] if "PyTorch" in d else PALETTE["slate"])
        for m, d in zip(comp_sorted["model"], comp_sorted["display_name"])
    ]
    y_pos = np.arange(len(comp_sorted))
    xerr_low = comp_sorted["test_rmse"] - comp_sorted["rmse_ci_low"]
    xerr_high = comp_sorted["rmse_ci_high"] - comp_sorted["test_rmse"]

    axes[0].barh(
        y_pos,
        comp_sorted["test_rmse"],
        xerr=[xerr_low, xerr_high],
        color=colors_bar,
        alpha=0.88,
        capsize=3.5,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
    )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(comp_sorted["display_name"])
    for idx, row in comp_sorted.iterrows():
        axes[0].text(
            row["rmse_ci_high"] + 6,
            idx,
            f"{row['test_rmse']:.1f}",
            va="center",
            fontsize=8.5,
            fontweight="semibold",
        )
    axes[0].set_xlim(0, comp_sorted["rmse_ci_high"].max() * 1.18)
    axes[0].set_title("(a) Held-Out Test RMSE (95% Bootstrap CI)")
    axes[0].set_xlabel("Test RMSE (bikes/hour, lower is better)")

    r2_err_low = comp_sorted["test_r2"] - comp_sorted["r2_ci_low"]
    r2_err_high = comp_sorted["r2_ci_high"] - comp_sorted["test_r2"]
    axes[1].barh(
        y_pos,
        comp_sorted["test_r2"],
        xerr=[r2_err_low, r2_err_high],
        color=colors_bar,
        alpha=0.88,
        capsize=3.5,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(comp_sorted))
    for idx, row in comp_sorted.iterrows():
        axes[1].text(
            row["r2_ci_high"] + 0.012,
            idx,
            f"{row['test_r2']:.3f}",
            va="center",
            fontsize=8.5,
            fontweight="semibold",
        )
    axes[1].set_xlim(0.45, 1.05)
    axes[1].set_title("(b) Held-Out Test R² Variance Explained (95% CI)")
    axes[1].set_xlabel("Test R² Score (higher is better)")

    merged_op = comp_df.merge(op_df, on=["model", "display_name"])
    for _, r in merged_op.iterrows():
        c = (
            PALETTE["green"]
            if r["model"] == champion_model
            else (PALETTE["blue"] if "PyTorch" in r["family"] else PALETTE["orange"])
        )
        axes[2].scatter(
            r["single_inference_ms"],
            r["test_rmse"],
            s=115,
            color=c,
            edgecolors="#222222",
            zorder=5,
        )
        axes[2].annotate(
            r["model"],
            (r["single_inference_ms"], r["test_rmse"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.2,
        )
    axes[2].set_title("(c) Operational Accuracy-Latency Pareto Frontier")
    axes[2].set_xlabel("Single-Sample CPU Inference Latency (ms)")
    axes[2].set_ylabel("Held-Out Test RMSE (bikes/hour)")

    fig.suptitle(
        "Stage 5 Quantitative Model Benchmarking Across Baselines and PyTorch Architectures",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig09_model_comparison_bootstrap_ci.png")

    # --- Figure 10: Actual vs. Predicted Parity & Residual Diagnostics ---
    champ_pred = test_preds[champion_model]
    residuals = y_true - champ_pred

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    sc = axes[0].scatter(
        y_true,
        champ_pred,
        c=df_test["hour"],
        cmap="viridis",
        s=14,
        alpha=0.55,
        edgecolors="none",
    )
    lim_max = max(float(y_true.max()), float(champ_pred.max())) * 1.04
    axes[0].plot([0, lim_max], [0, lim_max], color=PALETTE["red"], linestyle="--", linewidth=1.8, label="1:1 Ideal Parity")
    cbar = fig.colorbar(sc, ax=axes[0], pad=0.02)
    cbar.set_label("Hour of Day (0-23)")
    axes[0].set_xlim(-40, lim_max)
    axes[0].set_ylim(-40, lim_max)
    axes[0].set_title(f"(a) {champion_model}: Actual vs. Predicted")
    axes[0].set_xlabel("Observed Rented Bike Count (bikes/h)")
    axes[0].set_ylabel("Predicted Rented Bike Count (bikes/h)")
    axes[0].legend(loc="upper left")

    axes[1].scatter(
        champ_pred,
        residuals,
        s=13,
        alpha=0.40,
        color=PALETTE["blue"],
        edgecolors="none",
    )
    axes[1].axhline(0.0, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Zero Residual")
    axes[1].axhline(q90_interval, color=PALETTE["orange"], linestyle=":", linewidth=1.4, label=f"±90% Conformal (±{q90_interval:.0f})")
    axes[1].axhline(-q90_interval, color=PALETTE["orange"], linestyle=":", linewidth=1.4)
    axes[1].set_title(f"(b) Residuals vs. Predicted ({champion_model})")
    axes[1].set_xlabel("Predicted Rented Bike Count (bikes/h)")
    axes[1].set_ylabel("Residual Error y - ŷ (bikes/h)")
    axes[1].legend(loc="upper left", fontsize=8.2)

    for m_name, color, ls in [
        ("RidgeRegression", PALETTE["slate"], ":"),
        ("TabularResNet", PALETTE["blue"], "--"),
        ("CNNLSTMAttention", PALETTE["green"], "-"),
    ]:
        err_m = y_true - test_preds[m_name]
        sns.kdeplot(err_m, ax=axes[2], color=color, linestyle=ls, linewidth=2.0, label=m_name)
    axes[2].axvline(0.0, color="#222222", linewidth=1.0)
    axes[2].set_xlim(-750, 750)
    axes[2].set_title("(c) Held-Out Residual Error Density Comparison")
    axes[2].set_xlabel("Residual Error y - ŷ (bikes/h)")
    axes[2].set_ylabel("Probability Density")
    axes[2].legend(loc="upper right")

    fig.suptitle(
        "Goodness-of-Fit, Heteroscedasticity Check, and Residual Error Concentration",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig10_actual_vs_predicted_and_residuals.png")

    # --- Figure 11: Contiguous Held-Out Test Block Forecast Overlays (Spring & Autumn) ---
    df_test_plot = df_test.copy()
    df_test_plot["pred_cnn_attn"] = test_preds["CNNLSTMAttention"]
    df_test_plot["pred_resnet"] = test_preds["TabularResNet"]
    df_test_plot["pred_ridge"] = test_preds["RidgeRegression"]

    spring_win = df_test_plot[
        (df_test_plot["timestamp"] >= "2018-05-26") & (df_test_plot["timestamp"] <= "2018-05-31 23:00:00")
    ]
    autumn_win = df_test_plot[
        (df_test_plot["timestamp"] >= "2018-10-26") & (df_test_plot["timestamp"] <= "2018-10-31 23:00:00")
    ]

    fig, axes = plt.subplots(2, 1, figsize=(14.6, 7.2))
    for ax, win, panel_title in [
        (axes[0], spring_win, "(a) High-Demand Spring Held-Out Test Block (26 May - 31 May 2018)"),
        (axes[1], autumn_win, "(b) Variable-Weather Autumn Held-Out Test Block (26 Oct - 31 Oct 2018)"),
    ]:
        champ_col = "pred_cnn_attn" if champion_model == "CNNLSTMAttention" else "pred_resnet"
        ax.fill_between(
            win["timestamp"],
            np.maximum(0.0, win[champ_col] - q90_interval),
            win[champ_col] + q90_interval,
            color=PALETTE["green"],
            alpha=0.16,
            label=f"90% Conformal Band (±{q90_interval:.0f} bikes/h)",
        )
        ax.plot(
            win["timestamp"],
            win["rented_bike_count"],
            color="#111111",
            linewidth=2.1,
            label="Observed Ground Truth",
        )
        ax.plot(
            win["timestamp"],
            win["pred_cnn_attn"],
            color=PALETTE["green"],
            linewidth=1.8,
            linestyle="-",
            label="CNN-LSTM-Attention (24h)",
        )
        ax.plot(
            win["timestamp"],
            win["pred_resnet"],
            color=PALETTE["blue"],
            linewidth=1.5,
            linestyle="--",
            label="TabularResNet",
        )
        ax.plot(
            win["timestamp"],
            win["pred_ridge"],
            color=PALETTE["red"],
            linewidth=1.2,
            linestyle=":",
            alpha=0.85,
            label="Ridge Baseline",
        )
        ax.set_title(panel_title)
        ax.set_ylabel("Rented Bike Count (bikes/h)")
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.legend(loc="upper right", ncol=3, fontsize=8.3)
    axes[1].set_xlabel("Held-Out Test Timestamp")

    fig.suptitle(
        "Multi-Day Hourly Demand Tracking Across Peak Commutes and Rain Transitions",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, "fig11_timeseries_forecast_overlay_test_week.png")

    # --- Figure 12: Slice-Based Error Heatmaps (Season & Operational Regime) ---
    focus_models = [
        "RidgeRegression",
        "HistGradientBoosting",
        "DeepMLP",
        "TabularResNet",
        "StackedLSTM",
        "CNNLSTMAttention",
    ]
    season_piv = (
        slice_df[
            (slice_df["slice_dimension"] == "seasons")
            & (slice_df["model"].isin(focus_models))
        ]
        .pivot(index="model", columns="slice_name", values="mae")
        .reindex(index=focus_models, columns=SEASON_ORDER)
    )
    op_piv = (
        slice_df[
            (slice_df["slice_dimension"] == "operational_slice")
            & (slice_df["model"].isin(focus_models))
        ]
        .pivot(index="model", columns="slice_name", values="mae")
        .reindex(index=focus_models)
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    sns.heatmap(
        season_piv,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws={"label": "Test MAE (bikes/hour)"},
        ax=axes[0],
    )
    axes[0].set_title("(a) Disaggregated Test MAE Across Seasons")
    axes[0].set_xlabel("Season")
    axes[0].set_ylabel("Model Architecture")

    sns.heatmap(
        op_piv,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws={"label": "Test MAE (bikes/hour)"},
        ax=axes[1],
    )
    axes[1].set_title("(b) Disaggregated Test MAE Across Operational Regimes")
    axes[1].set_xlabel("Commuter / Operational Regime")
    axes[1].set_ylabel("")
    plt.setp(axes[1].get_xticklabels(), rotation=22, ha="right")

    fig.suptitle(
        "Slice-Based Fairness and Failure-Mode Audit Across Seasons and Rush-Hour Regimes",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig12_slice_based_error_heatmap.png")

    # --- Figure 13: Explainable AI (SHAP on TabularResNet & Temporal Attention on CNN-LSTM) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4))

    top_shap = shap_df.head(14).iloc[::-1]
    axes[0].barh(
        top_shap["feature"],
        top_shap["mean_abs_shap_bikes"],
        color=PALETTE["blue"],
        alpha=0.88,
    )
    for idx, val in enumerate(top_shap["mean_abs_shap_bikes"]):
        axes[0].text(val + 3.0, idx, f"{val:.1f}", va="center", fontsize=8.3)
    axes[0].set_xlim(0, float(top_shap["mean_abs_shap_bikes"].max()) * 1.18)
    axes[0].set_title("(a) TabularResNet Global SHAP Importance (Top 14 Features)")
    axes[0].set_xlabel("Mean |SHAP Value| Impact on Demand (bikes/hour)")

    x_lags = attn_df["step_index"]
    axes[1].plot(
        x_lags,
        attn_df["mean_attn_commute_peaks"],
        color=PALETTE["navy"],
        marker="o",
        markersize=4.5,
        linewidth=2.1,
        label="Workday Commute Peaks (07-09h & 17-20h)",
    )
    axes[1].plot(
        x_lags,
        attn_df["mean_attn_rain_events"],
        color=PALETTE["red"],
        marker="s",
        markersize=4.5,
        linewidth=2.0,
        linestyle="--",
        label="Active Precipitation Hours (Rainfall > 0)",
    )
    axes[1].plot(
        x_lags,
        attn_df["mean_attn_weekend_leisure"],
        color=PALETTE["orange"],
        marker="^",
        markersize=4.5,
        linewidth=1.8,
        linestyle=":",
        label="Weekend / Holiday Leisure (12-18h)",
    )
    tick_idx = [0, 4, 8, 12, 16, 20, 23]
    axes[1].set_xticks(tick_idx)
    axes[1].set_xticklabels([attn_df["lag_label"].iloc[i] for i in tick_idx], rotation=20)
    axes[1].set_title("(b) CNN-LSTM-Attention Temporal Weights Across 24h Lookback")
    axes[1].set_xlabel("Historical Lookback Timestep Relative to Forecast Hour t")
    axes[1].set_ylabel("Mean Bahdanau Attention Weight α")
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Explainable Deep Learning: Feature Attribution (SHAP) and 24-Hour Temporal Attention",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig13_shap_and_temporal_attention_xai.png")


def run_evaluation(train_artifacts: Dict[str, Any]) -> Dict[str, Any]:
    """Execute complete Stage 5 Evaluation, export CSV/JSON metrics & registry, and save figures."""
    set_all_seeds(GLOBAL_SEED)
    bundle: PreparedDataBundle = train_artifacts["bundle"]
    val_idx = bundle.split_indices["val"]
    test_idx = bundle.split_indices["test"]

    df_val = bundle.df.iloc[val_idx]
    df_test = bundle.df.iloc[test_idx]

    y_val = df_val["rented_bike_count"].to_numpy(dtype=float)
    func_val = df_val["is_functioning"].to_numpy(dtype=float)
    y_test = df_test["rented_bike_count"].to_numpy(dtype=float)
    func_test = df_test["is_functioning"].to_numpy(dtype=float)

    val_preds = {m: train_artifacts["predictions"][m]["val"] for m in MODEL_ORDER}
    test_preds = {m: train_artifacts["predictions"][m]["test"] for m in MODEL_ORDER}

    cis, p_values = bootstrap_confidence_intervals(
        y_test, test_preds, n_boot=1000, seed=GLOBAL_SEED
    )

    comp_rows = []
    conformal_q90_by_model: Dict[str, float] = {}

    for m_name in MODEL_ORDER:
        val_m = compute_point_metrics(y_val, val_preds[m_name], func_val)
        test_m = compute_point_metrics(y_test, test_preds[m_name], func_test)
        ci_m = cis[m_name]

        # Calibrate 90% conformal residual half-width strictly on active Validation hours
        act_val_res = np.abs(y_val[func_val > 0.5] - val_preds[m_name][func_val > 0.5])
        q90 = float(np.quantile(act_val_res, 0.90))
        conformal_q90_by_model[m_name] = round(q90, 2)

        # Empirical test coverage of 90% conformal band on active hours
        act_test = func_test > 0.5
        in_band = np.abs(y_test[act_test] - test_preds[m_name][act_test]) <= q90
        coverage_90 = float(np.mean(in_band) * 100.0)

        comp_rows.append(
            {
                "model": m_name,
                "display_name": MODEL_DISPLAY[m_name],
                "val_rmse": round(val_m["rmse"], 2),
                "val_mae": round(val_m["mae"], 2),
                "val_r2": round(val_m["r2"], 4),
                "test_rmse": round(test_m["rmse"], 2),
                "rmse_ci_low": round(ci_m["rmse_ci"][0], 2),
                "rmse_ci_high": round(ci_m["rmse_ci"][1], 2),
                "test_mae": round(test_m["mae"], 2),
                "mae_ci_low": round(ci_m["mae_ci"][0], 2),
                "mae_ci_high": round(ci_m["mae_ci"][1], 2),
                "test_medae": round(test_m["medae"], 2),
                "test_r2": round(test_m["r2"], 4),
                "r2_ci_low": round(ci_m["r2_ci"][0], 4),
                "r2_ci_high": round(ci_m["r2_ci"][1], 4),
                "active_test_rmse": round(test_m["active_rmse"], 2),
                "active_smape_pct": round(test_m["active_smape_pct"], 2),
                "conformal_q90_halfwidth": round(q90, 2),
                "conformal_test_coverage_pct": round(coverage_90, 2),
                "bootstrap_pvalue_vs_best_dl": p_values[m_name],
            }
        )

    comp_df = pd.DataFrame(comp_rows).sort_values("test_rmse").reset_index(drop=True)
    save_metrics_df(comp_df, "model_comparison_test_ci")

    # Identify best overall DL model & best point-in-time tabular DL model for Flask deployment
    dl_sub = comp_df[comp_df["model"].isin(["DeepMLP", "TabularResNet", "StackedLSTM", "CNNLSTMAttention"])]
    champion_overall = str(dl_sub.iloc[0]["model"])

    tab_dl_sub = comp_df[comp_df["model"].isin(["DeepMLP", "TabularResNet"])]
    champion_tabular = str(tab_dl_sub.iloc[0]["model"])

    seq_dl_sub = comp_df[comp_df["model"].isin(["StackedLSTM", "CNNLSTMAttention"])]
    champion_sequence = str(seq_dl_sub.iloc[0]["model"])

    op_df = benchmark_inference_latency(train_artifacts)
    slice_df = compute_slice_error_analysis(df_test, test_preds)
    shap_df, _, attn_df = run_xai_explanations(train_artifacts)

    generate_evaluation_figures(
        train_artifacts=train_artifacts,
        comp_df=comp_df,
        op_df=op_df,
        slice_df=slice_df,
        shap_df=shap_df,
        attn_df=attn_df,
        champion_model=champion_overall,
        q90_interval=conformal_q90_by_model[champion_overall],
    )

    # Save canonical deployment registry in models/model_registry.json
    registry_payload = {
        "project": "Seoul Bike Sharing Demand Forecasting (CSI_7_DEL)",
        "seed": GLOBAL_SEED,
        "champion_overall_dl": champion_overall,
        "champion_tabular_dl": champion_tabular,
        "champion_sequence_dl": champion_sequence,
        "conformal_q90_intervals": conformal_q90_by_model,
        "models": {
            row["model"]: {
                "display_name": row["display_name"],
                "test_rmse": row["test_rmse"],
                "test_mae": row["test_mae"],
                "test_r2": row["test_r2"],
                "rmse_ci_95": [row["rmse_ci_low"], row["rmse_ci_high"]],
                "conformal_q90": row["conformal_q90_halfwidth"],
                "conformal_coverage_pct": row["conformal_test_coverage_pct"],
            }
            for _, row in comp_df.iterrows()
        },
        "checkpoints": {
            "DeepMLP": "deep_mlp.pt",
            "TabularResNet": "tabular_resnet.pt",
            "StackedLSTM": "stacked_lstm.pt",
            "CNNLSTMAttention": "cnn_lstm_attention.pt",
            "preprocessor": "preprocessor.joblib",
            "baselines": "baselines.joblib",
        },
    }
    (MODELS_DIR / "model_registry.json").write_text(
        json.dumps(registry_payload, indent=2), encoding="utf-8"
    )
    save_metrics_json(registry_payload, "model_registry_summary")

    # Also save a small sample 24h+ test slice CSV for one-click Flask batch testing
    sample_test_window = bundle.df.iloc[test_idx[:72]][
        [
            "date_str",
            "rented_bike_count",
            "hour",
            "temperature_c",
            "humidity_pct",
            "wind_speed_ms",
            "visibility_10m",
            "dew_point_c",
            "solar_radiation_mj",
            "rainfall_mm",
            "snowfall_cm",
            "seasons",
            "holiday",
            "functioning_day",
        ]
    ].copy()
    sample_test_window.to_csv(MODELS_DIR / "sample_test_72h.csv", index=False)

    return {
        "comp_df": comp_df,
        "op_df": op_df,
        "slice_df": slice_df,
        "shap_df": shap_df,
        "attn_df": attn_df,
        "registry": registry_payload,
    }
