"""Stage 3 (Data Preparation): Physics Cleaning, Feature Engineering, & No-Leakage Splits.

Implements:
1. Row-local Magnus-Tetens imputation for the 17 zero-humidity sensor dropouts.
2. Cyclical calendar encodings, rush-hour regime flags, and psychrometric Dew Point Depression
   (eliminating VIF > 10 collinearity with ambient temperature).
3. Intra-Month Contiguous Chronological Block Split:
   - Days 1-21  -> Train (6,048 rows, 69.0%)
   - Days 22-25 -> Validation (1,152 rows, 13.2%)
   - Days 26-31 -> Test (1,560 rows, 17.8%)
   Preserves multi-day contiguous hourly blocks across ALL 4 seasons while preventing
   same-day data leakage.
4. Train-only StandardScaler + OneHotEncoder fitting and construction of both 2D Tabular
   and 3D 24-hour Causal Sliding-Window PyTorch Datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from torch.utils.data import Dataset

from src.config import (
    GLOBAL_SEED,
    MODELS_DIR,
    PALETTE,
    SEASON_ORDER,
    SEQUENCE_LENGTH,
)
from src.eda import load_raw_dataset, magnus_expected_rh
from src.utils import (
    configure_academic_plot_style,
    save_figure,
    save_metrics_df,
    save_metrics_json,
    set_all_seeds,
)

CONTINUOUS_FEATURES: List[str] = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_ms",
    "visibility_10m",
    "solar_radiation_mj",
    "log_rainfall",
    "log_snowfall",
]

CYCLICAL_AND_BINARY_FEATURES: List[str] = [
    "hour_sin",
    "hour_cos",
    "hour_sin_k2",
    "hour_cos_k2",
    "hour_sin_k3",
    "hour_cos_k3",
    "hour_sin_k4",
    "hour_cos_k4",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
    "is_functioning",
    "is_morning_rush",
    "is_evening_rush",
    "is_leisure_peak",
    "is_raining",
    "is_snowing",
    "visibility_capped_flag",
    "is_daylight",
    "humidity_imputed_flag",
]

CATEGORICAL_FEATURES: List[str] = ["seasons"]


def engineer_features_from_clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, row-local cleaning and domain feature engineering.

    Can be called identically during offline training AND live single-row/batch
    Flask inference with zero cross-row target leakage.
    """
    out = df.copy()

    # 1. Physics-informed repair of Humidity(%) == 0 sensor anomalies
    out["humidity_pct"] = out["humidity_pct"].astype(float)
    zero_rh_mask = out["humidity_pct"] <= 0.0
    out["humidity_imputed_flag"] = zero_rh_mask.astype(float)
    if zero_rh_mask.any():
        out.loc[zero_rh_mask, "humidity_pct"] = magnus_expected_rh(
            out.loc[zero_rh_mask, "temperature_c"].to_numpy(dtype=float),
            out.loc[zero_rh_mask, "dew_point_c"].to_numpy(dtype=float),
        )

    # 2. Temporal parsing & cyclical unit-circle projections
    if "timestamp" not in out.columns:
        out["date"] = pd.to_datetime(out["date_str"], format="%d/%m/%Y")
        out["timestamp"] = out["date"] + pd.to_timedelta(out["hour"], unit="h")

    hour = out["hour"].astype(float)
    dow = out["timestamp"].dt.dayofweek.astype(float)
    month = out["timestamp"].dt.month.astype(float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["hour_sin_k2"] = np.sin(4.0 * np.pi * hour / 24.0)
    out["hour_cos_k2"] = np.cos(4.0 * np.pi * hour / 24.0)
    out["hour_sin_k3"] = np.sin(6.0 * np.pi * hour / 24.0)
    out["hour_cos_k3"] = np.cos(6.0 * np.pi * hour / 24.0)
    out["hour_sin_k4"] = np.sin(8.0 * np.pi * hour / 24.0)
    out["hour_cos_k4"] = np.cos(8.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # 3. Calendar & commuter operational flags
    is_weekend_bool = dow >= 5
    is_holiday_bool = out["holiday"].astype(str) == "Holiday"
    non_working = is_weekend_bool | is_holiday_bool

    out["is_weekend"] = is_weekend_bool.astype(float)
    out["is_holiday"] = is_holiday_bool.astype(float)
    out["is_functioning"] = (out["functioning_day"].astype(str) == "Yes").astype(float)
    out["is_morning_rush"] = ((~non_working) & out["hour"].isin([7, 8, 9])).astype(float)
    out["is_evening_rush"] = ((~non_working) & out["hour"].isin([17, 18, 19, 20])).astype(float)
    out["is_leisure_peak"] = (non_working & out["hour"].between(12, 18)).astype(float)

    # 4. Psychrometric & non-linear weather features (drops raw dew_point_c to remove VIF>10)
    out["dew_point_depression_c"] = np.maximum(
        0.0, out["temperature_c"].astype(float) - out["dew_point_c"].astype(float)
    )
    out["temp_humidity_interaction"] = out["temperature_c"].astype(float) * (
        out["humidity_pct"].astype(float) / 100.0
    )
    out["is_raining"] = (out["rainfall_mm"].astype(float) > 0.0).astype(float)
    out["is_snowing"] = (out["snowfall_cm"].astype(float) > 0.0).astype(float)
    out["log_rainfall"] = np.log1p(np.maximum(0.0, out["rainfall_mm"].astype(float)))
    out["log_snowfall"] = np.log1p(np.maximum(0.0, out["snowfall_cm"].astype(float)))
    out["visibility_capped_flag"] = (out["visibility_10m"].astype(float) >= 2000.0).astype(float)
    out["is_daylight"] = (out["solar_radiation_mj"].astype(float) > 0.0).astype(float)

    out["seasons"] = pd.Categorical(out["seasons"], categories=SEASON_ORDER, ordered=True)
    return out


def assign_chronological_block_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign Intra-Month Contiguous Chronological Block Splits.

    Within each calendar month:
    - Days 01-21 -> 'train' (504 contiguous hours/month)
    - Days 22-25 -> 'val'   (96 contiguous hours/month)
    - Days 26-31 -> 'test'  (120-144 contiguous hours/month)
    """
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    day_of_month = out["timestamp"].dt.day
    conditions = [
        day_of_month <= 21,
        (day_of_month >= 22) & (day_of_month <= 25),
        day_of_month >= 26,
    ]
    choices = ["train", "val", "test"]
    out["split"] = np.select(conditions, choices, default="train")
    return out


def build_feature_transformer() -> ColumnTransformer:
    """Construct sklearn ColumnTransformer fitted strictly on Training data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CONTINUOUS_FEATURES),
            ("passthrough_flags", "passthrough", CYCLICAL_AND_BINARY_FEATURES),
            (
                "season_ohe",
                OneHotEncoder(
                    categories=[SEASON_ORDER], drop="first", sparse_output=False
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return clean human-readable feature names matching transformed columns."""
    season_ohe: OneHotEncoder = preprocessor.named_transformers_["season_ohe"]
    season_names = [f"season_{cat.lower()}" for cat in season_ohe.categories_[0][1:]]
    return list(CONTINUOUS_FEATURES) + list(CYCLICAL_AND_BINARY_FEATURES) + season_names


class BikeTabularDataset(Dataset):
    """PyTorch Dataset for 2D point-in-time tabular deep learning models."""

    def __init__(
        self,
        x: np.ndarray,
        y_raw: np.ndarray,
        is_functioning: np.ndarray,
    ) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y_raw = torch.tensor(y_raw, dtype=torch.float32)
        self.y_log = torch.log1p(torch.clamp(self.y_raw, min=0.0))
        self.is_functioning = torch.tensor(is_functioning, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y_log[idx], self.y_raw[idx], self.is_functioning[idx]


class BikeSequenceDataset(Dataset):
    """PyTorch Dataset yielding causal 24-hour lookback tensors (T=24, D) for target indices."""

    def __init__(
        self,
        x_full_chronological: np.ndarray,
        y_raw_full: np.ndarray,
        is_func_full: np.ndarray,
        target_indices: np.ndarray,
        seq_len: int = SEQUENCE_LENGTH,
    ) -> None:
        self.x_full = x_full_chronological.astype(np.float32)
        self.y_raw_full = y_raw_full.astype(np.float32)
        self.is_func_full = is_func_full.astype(np.float32)
        self.target_indices = target_indices.astype(np.int64)
        self.seq_len = seq_len

        # Pre-materialize causal windows [t - seq_len + 1 ... t] with edge padding at t < seq_len - 1
        n_samples = len(self.target_indices)
        n_features = self.x_full.shape[1]
        windows = np.empty((n_samples, seq_len, n_features), dtype=np.float32)
        for i, t_idx in enumerate(self.target_indices):
            start = t_idx - seq_len + 1
            if start >= 0:
                windows[i] = self.x_full[start : t_idx + 1]
            else:
                pad_len = -start
                pad_rows = np.repeat(self.x_full[[0]], pad_len, axis=0)
                windows[i] = np.vstack([pad_rows, self.x_full[0 : t_idx + 1]])

        self.x_seq = torch.tensor(windows, dtype=torch.float32)
        self.y_raw = torch.tensor(self.y_raw_full[self.target_indices], dtype=torch.float32)
        self.y_log = torch.log1p(torch.clamp(self.y_raw, min=0.0))
        self.is_functioning = torch.tensor(
            self.is_func_full[self.target_indices], dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_seq[idx], self.y_log[idx], self.y_raw[idx], self.is_functioning[idx]


@dataclass
class PreparedDataBundle:
    """Container holding processed splits, datasets, feature names, and metadata."""

    df: pd.DataFrame
    preprocessor: ColumnTransformer
    feature_names: List[str]
    x_all: np.ndarray
    split_indices: Dict[str, np.ndarray]
    tabular_datasets: Dict[str, BikeTabularDataset]
    sequence_datasets: Dict[str, BikeSequenceDataset]


def generate_prep_diagnostics(
    df: pd.DataFrame, preprocessor: ColumnTransformer, feature_names: List[str]
) -> None:
    """Export Stage 3 split audit, post-engineering VIF, and Figure 07."""
    # Split summary metrics
    split_rows = []
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        season_counts = sub["seasons"].value_counts().to_dict()
        split_rows.append(
            {
                "split": split_name,
                "row_count": int(len(sub)),
                "pct_total": round(len(sub) / len(df) * 100.0, 2),
                "functioning_yes": int((sub["functioning_day"] == "Yes").sum()),
                "functioning_no": int((sub["functioning_day"] == "No").sum()),
                "target_mean": round(float(sub["rented_bike_count"].mean()), 2),
                "target_median": round(float(sub["rented_bike_count"].median()), 2),
                "target_std": round(float(sub["rented_bike_count"].std(ddof=1)), 2),
                "winter_rows": int(season_counts.get("Winter", 0)),
                "spring_rows": int(season_counts.get("Spring", 0)),
                "summer_rows": int(season_counts.get("Summer", 0)),
                "autumn_rows": int(season_counts.get("Autumn", 0)),
            }
        )
    split_df = pd.DataFrame(split_rows)
    save_metrics_df(split_df, "split_verification_summary")

    # Post-engineering continuous VIF on Train split
    train_cont = df.loc[df["split"] == "train", CONTINUOUS_FEATURES].astype(float)
    train_cont_const = train_cont.assign(intercept=1.0)
    post_vif_rows = []
    for idx, col in enumerate(CONTINUOUS_FEATURES):
        post_vif_rows.append(
            {
                "feature": col,
                "post_engineering_vif": round(
                    float(variance_inflation_factor(train_cont_const.values, idx)), 3
                ),
            }
        )
    post_vif_df = pd.DataFrame(post_vif_rows).sort_values(
        "post_engineering_vif", ascending=False
    )
    save_metrics_df(post_vif_df, "post_engineering_vif")

    # Feature engineering manifest
    manifest_rows = [{"index": i, "feature_name": fn} for i, fn in enumerate(feature_names)]
    save_metrics_df(pd.DataFrame(manifest_rows), "feature_engineering_manifest")

    # Save scaler mean/scale proof for no-leakage unit tests
    scaler: StandardScaler = preprocessor.named_transformers_["num"]
    save_metrics_json(
        {
            "fitted_on_split": "train",
            "train_row_count": int((df["split"] == "train").sum()),
            "continuous_features": CONTINUOUS_FEATURES,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "total_model_features": len(feature_names),
            "sequence_length": SEQUENCE_LENGTH,
        },
        "preprocessing_scaler_audit",
    )

    # --- Figure 07: Chronological Block Split Timeline & Post-Selection VIF ---
    configure_academic_plot_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    split_colors = {
        "train": PALETTE["blue"],
        "val": PALETTE["orange"],
        "test": PALETTE["green"],
    }
    daily_split = (
        df.groupby(["date", "split"], observed=False)["rented_bike_count"]
        .mean()
        .reset_index()
    )
    for sp, label in [
        ("train", "Train (Days 1-21 / month, 69.0%)"),
        ("val", "Validation (Days 22-25 / month, 13.2%)"),
        ("test", "Test (Days 26-End / month, 17.8%)"),
    ]:
        sub = daily_split[daily_split["split"] == sp]
        axes[0].scatter(
            sub["date"],
            sub["rented_bike_count"],
            s=18,
            color=split_colors[sp],
            alpha=0.88,
            label=label,
        )
    axes[0].set_title("(a) Intra-Month Contiguous Chronological Block Split Across All 4 Seasons")
    axes[0].set_xlabel("Date (Dec 2017 - Nov 2018)")
    axes[0].set_ylabel("Daily Mean Hourly Rentals (bikes/hour)")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend(loc="upper left", fontsize=8.5)

    vif_sorted = post_vif_df.sort_values("post_engineering_vif", ascending=True)
    axes[1].barh(
        vif_sorted["feature"],
        vif_sorted["post_engineering_vif"],
        color=PALETTE["green"],
        alpha=0.85,
    )
    axes[1].axvline(5.0, color=PALETTE["orange"], linestyle="--", linewidth=1.4, label="Moderate VIF = 5")
    axes[1].axvline(10.0, color=PALETTE["red"], linestyle="--", linewidth=1.4, label="Severe VIF = 10")
    for idx, val in enumerate(vif_sorted["post_engineering_vif"]):
        axes[1].text(val + 0.15, idx, f"{val:.2f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(11.5, float(vif_sorted["post_engineering_vif"].max()) + 2.0))
    axes[1].set_title("(b) Post-Engineering Continuous VIF (Dew Point Replaced)")
    axes[1].set_xlabel("Variance Inflation Factor (Train Split)")
    axes[1].legend(loc="lower right")

    fig.suptitle(
        "Stage 3 Data Preparation: Leakage-Free Temporal Partitioning and Collinearity Resolution",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig07_chronological_split_and_feature_vif.png")


def prepare_datasets(save_artifacts: bool = True) -> PreparedDataBundle:
    """Execute complete Stage 3 Data Preparation and return PyTorch Dataset bundle."""
    set_all_seeds(GLOBAL_SEED)
    raw_df = load_raw_dataset()
    df = engineer_features_from_clean_df(raw_df)
    df = assign_chronological_block_splits(df)

    train_mask = df["split"] == "train"
    preprocessor = build_feature_transformer()
    # STRICT NO-LEAKAGE CONTRACT: fit exclusively on Train split
    preprocessor.fit(df.loc[train_mask])

    x_all = preprocessor.transform(df).astype(np.float32)
    y_all = df["rented_bike_count"].to_numpy(dtype=np.float32)
    func_all = df["is_functioning"].to_numpy(dtype=np.float32)
    feature_names = get_transformed_feature_names(preprocessor)

    split_indices: Dict[str, np.ndarray] = {}
    tabular_datasets: Dict[str, BikeTabularDataset] = {}
    sequence_datasets: Dict[str, BikeSequenceDataset] = {}

    for sp in ["train", "val", "test"]:
        idx = np.flatnonzero((df["split"] == sp).to_numpy())
        split_indices[sp] = idx
        tabular_datasets[sp] = BikeTabularDataset(x_all[idx], y_all[idx], func_all[idx])
        sequence_datasets[sp] = BikeSequenceDataset(
            x_all, y_all, func_all, idx, seq_len=SEQUENCE_LENGTH
        )

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "preprocessor": preprocessor,
                "feature_names": feature_names,
                "continuous_features": CONTINUOUS_FEATURES,
                "cyclical_and_binary_features": CYCLICAL_AND_BINARY_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "sequence_length": SEQUENCE_LENGTH,
                "seed": GLOBAL_SEED,
            },
            MODELS_DIR / "preprocessor.joblib",
        )
        generate_prep_diagnostics(df, preprocessor, feature_names)

    return PreparedDataBundle(
        df=df,
        preprocessor=preprocessor,
        feature_names=feature_names,
        x_all=x_all,
        split_indices=split_indices,
        tabular_datasets=tabular_datasets,
        sequence_datasets=sequence_datasets,
    )


if __name__ == "__main__":
    prepare_datasets(save_artifacts=True)
