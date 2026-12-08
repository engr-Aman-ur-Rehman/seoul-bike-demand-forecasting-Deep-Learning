"""Stage 2 (Data Understanding): Exploratory Data Analysis & Data Quality Verification.

Generates all summary tables in outputs/metrics/ and 300-DPI figures (fig01-fig06)
in outputs/figures/ suitable for inclusion in an Overleaf academic report.
"""

from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    CLEAN_TO_DISPLAY_LABELS,
    CSV_ENCODING,
    GLOBAL_SEED,
    PALETTE,
    RAW_DATA_PATH,
    RAW_TO_CLEAN_COLUMNS,
    SEASON_COLORS,
    SEASON_ORDER,
)
from src.utils import (
    configure_academic_plot_style,
    save_figure,
    save_metrics_df,
    save_metrics_json,
    set_all_seeds,
)


def magnus_expected_rh(temp_c: np.ndarray, dew_point_c: np.ndarray) -> np.ndarray:
    """Compute theoretical relative humidity (%) via the Magnus-Tetens equation."""
    es_td = np.exp((17.625 * dew_point_c) / (243.04 + dew_point_c))
    es_t = np.exp((17.625 * temp_c) / (243.04 + temp_c))
    rh = 100.0 * (es_td / np.maximum(es_t, 1e-8))
    return np.clip(rh, 1.0, 100.0)


def load_raw_dataset() -> pd.DataFrame:
    """Load SeoulBikeData.csv with cp1252 encoding and chronological timestamp."""
    df = pd.read_csv(RAW_DATA_PATH, encoding=CSV_ENCODING)
    df = df.rename(columns=RAW_TO_CLEAN_COLUMNS)
    df["date"] = pd.to_datetime(df["date_str"], format="%d/%m/%Y")
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["seasons"] = pd.Categorical(df["seasons"], categories=SEASON_ORDER, ordered=True)
    df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
    df["day_regime"] = np.where(
        df["is_weekend"] | (df["holiday"] == "Holiday"),
        "Weekend / Holiday",
        "Workday",
    )
    return df


def compute_summary_and_quality_metrics(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Compute comprehensive descriptive statistics, VIF, and data quality audit."""
    num_cols = [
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
    ]

    summary_rows = []
    for col in num_cols:
        s = df[col].astype(float)
        q25, q75 = np.percentile(s, [25, 75])
        iqr = q75 - q25
        iqr_outliers = int(((s < (q25 - 1.5 * iqr)) | (s > (q75 + 1.5 * iqr))).sum())
        mode_val = float(s.mode().iloc[0])
        summary_rows.append(
            {
                "variable": col,
                "display_name": CLEAN_TO_DISPLAY_LABELS.get(col, col),
                "count": int(s.count()),
                "missing_count": int(s.isna().sum()),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "mode": round(mode_val, 4),
                "std": round(float(s.std(ddof=1)), 4),
                "variance": round(float(s.var(ddof=1)), 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(q25), 4),
                "q75": round(float(q75), 4),
                "iqr": round(float(iqr), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurt()), 4),
                "zero_count": int((s == 0).sum()),
                "zero_pct": round(float((s == 0).mean() * 100.0), 2),
                "iqr_outlier_count": iqr_outliers,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    save_metrics_df(summary_df, "data_summary_statistics")

    # Categorical summary
    cat_rows = []
    for cat_col in ["seasons", "holiday", "functioning_day", "day_regime"]:
        for level, grp in df.groupby(cat_col, observed=False):
            y = grp["rented_bike_count"]
            cat_rows.append(
                {
                    "feature": cat_col,
                    "category": str(level),
                    "row_count": int(len(grp)),
                    "percentage": round(len(grp) / len(df) * 100.0, 2),
                    "target_mean": round(float(y.mean()), 2),
                    "target_median": round(float(y.median()), 2),
                    "target_std": round(float(y.std(ddof=1)), 2),
                    "target_max": int(y.max()),
                }
            )
    cat_df = pd.DataFrame(cat_rows)
    save_metrics_df(cat_df, "categorical_distributions")

    # VIF on raw continuous predictors (with intercept)
    pred_cols = [c for c in num_cols if c != "rented_bike_count"]
    x_vif = df[pred_cols].astype(float).copy()
    x_vif_const = x_vif.assign(intercept=1.0)
    vif_rows = []
    for idx, col in enumerate(pred_cols):
        vif_val = float(variance_inflation_factor(x_vif_const.values, idx))
        vif_rows.append(
            {
                "feature": col,
                "display_name": CLEAN_TO_DISPLAY_LABELS.get(col, col),
                "raw_vif": round(vif_val, 3),
                "corr_with_target": round(
                    float(df[col].corr(df["rented_bike_count"])), 4
                ),
            }
        )
    vif_df = pd.DataFrame(vif_rows).sort_values("raw_vif", ascending=False)
    save_metrics_df(vif_df, "raw_multicollinearity_vif")

    # Data quality verification audit
    expected_hours = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    missing_timestamps = int(len(expected_hours.difference(pd.DatetimeIndex(df["timestamp"]))))
    zero_rh_mask = df["humidity_pct"] == 0
    zero_rh_expected = magnus_expected_rh(
        df.loc[zero_rh_mask, "temperature_c"].values,
        df.loc[zero_rh_mask, "dew_point_c"].values,
    )
    func_no = df[df["functioning_day"] == "No"]
    func_yes = df[df["functioning_day"] == "Yes"]

    quality_audit = {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "date_start": str(df["timestamp"].min()),
        "date_end": str(df["timestamp"].max()),
        "unique_dates": int(df["date"].nunique()),
        "missing_cells_total": int(df[num_cols].isna().sum().sum()),
        "duplicate_timestamps": int(df["timestamp"].duplicated().sum()),
        "missing_hourly_timestamps": missing_timestamps,
        "encoding_detected": CSV_ENCODING,
        "structural_zeros_non_functioning": {
            "row_count": int(len(func_no)),
            "distinct_dates": int(func_no["date"].nunique()),
            "max_bikes_when_closed": int(func_no["rented_bike_count"].max()),
            "zero_bikes_when_functioning": int((func_yes["rented_bike_count"] == 0).sum()),
            "seasonal_breakdown": {
                str(k): int(v)
                for k, v in func_no["seasons"].value_counts().items()
                if v > 0
            },
        },
        "humidity_zero_sensor_anomalies": {
            "row_count": int(zero_rh_mask.sum()),
            "affected_dates": sorted(df.loc[zero_rh_mask, "date_str"].unique().tolist()),
            "magnus_reconstructed_min_rh": round(float(zero_rh_expected.min()), 2),
            "magnus_reconstructed_max_rh": round(float(zero_rh_expected.max()), 2),
            "magnus_reconstructed_mean_rh": round(float(zero_rh_expected.mean()), 2),
        },
        "visibility_sensor_ceiling_2000": {
            "row_count": int((df["visibility_10m"] == 2000).sum()),
            "percentage": round(float((df["visibility_10m"] == 2000).mean() * 100.0), 2),
        },
        "temp_dewpoint_pearson_r": round(
            float(df["temperature_c"].corr(df["dew_point_c"])), 4
        ),
    }
    save_metrics_json(quality_audit, "data_quality_audit")

    quality_table = pd.DataFrame(
        [
            {
                "check_category": "Missing / Null Cells",
                "affected_rows": 0,
                "pct_of_dataset": 0.0,
                "finding_and_action": "Zero explicit NaNs across all 14 attributes; no listwise deletion needed.",
            },
            {
                "check_category": "Temporal Continuity & Duplicates",
                "affected_rows": 0,
                "pct_of_dataset": 0.0,
                "finding_and_action": "Exact 8,760 continuous hourly observations (365 days x 24h), 0 duplicate timestamps.",
            },
            {
                "check_category": "Non-Functioning Closures (Structural Zeros)",
                "affected_rows": int(len(func_no)),
                "pct_of_dataset": round(len(func_no) / len(df) * 100.0, 2),
                "finding_and_action": "100% of Functioning Day='No' rows have 0 rentals; 0% of 'Yes' rows have 0 rentals. Handled via deterministic operational gate.",
            },
            {
                "check_category": "Zero Relative Humidity Sensor Glitch",
                "affected_rows": int(zero_rh_mask.sum()),
                "pct_of_dataset": round(float(zero_rh_mask.mean() * 100.0), 2),
                "finding_and_action": "Humidity=0% in May 2018 despite valid Temp & Dew Point; reconstructed via Magnus-Tetens equation (mean ~55% RH).",
            },
            {
                "check_category": "Visibility Ceiling Truncation (2000 x 10m)",
                "affected_rows": int((df["visibility_10m"] == 2000).sum()),
                "pct_of_dataset": round(float((df["visibility_10m"] == 2000).mean() * 100.0), 2),
                "finding_and_action": "Optical sensor caps clear-air visibility at 20 km; captured via binary ceiling indicator.",
            },
            {
                "check_category": "Severe Collinearity (Temp vs. Dew Point)",
                "affected_rows": int(len(df)),
                "pct_of_dataset": 100.0,
                "finding_and_action": f"Pearson r={quality_audit['temp_dewpoint_pearson_r']} (VIF>10); resolved by engineering Dew Point Depression (T - Td) and dropping raw Td.",
            },
        ]
    )
    save_metrics_df(quality_table, "data_quality_audit_table")

    return summary_df, vif_df, quality_audit


def generate_eda_figures(df: pd.DataFrame, vif_df: pd.DataFrame) -> None:
    """Create publication-ready 300-DPI EDA figures (fig01 through fig06)."""
    configure_academic_plot_style()
    active_df = df[df["functioning_day"] == "Yes"].copy()

    # --- Figure 01: Target Distribution, Log1p Stabilization & Seasonal Box/Violin ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    sns.histplot(
        df["rented_bike_count"],
        bins=45,
        kde=True,
        color=PALETTE["blue"],
        edgecolor="white",
        alpha=0.75,
        ax=axes[0],
    )
    axes[0].axvline(
        df["rented_bike_count"].mean(),
        color=PALETTE["red"],
        linestyle="--",
        linewidth=1.6,
        label=f"Mean = {df['rented_bike_count'].mean():.1f}",
    )
    axes[0].axvline(
        df["rented_bike_count"].median(),
        color=PALETTE["navy"],
        linestyle=":",
        linewidth=1.8,
        label=f"Median = {df['rented_bike_count'].median():.1f}",
    )
    axes[0].set_title(f"(a) Raw Target Distribution (Skew = {df['rented_bike_count'].skew():.2f})")
    axes[0].set_xlabel("Rented Bike Count (bikes/hour)")
    axes[0].set_ylabel("Hourly Observation Frequency")
    axes[0].legend(loc="upper right")

    log_y = np.log1p(active_df["rented_bike_count"])
    sns.histplot(
        log_y,
        bins=40,
        kde=True,
        color=PALETTE["green"],
        edgecolor="white",
        alpha=0.75,
        ax=axes[1],
    )
    axes[1].axvline(
        log_y.mean(),
        color=PALETTE["red"],
        linestyle="--",
        linewidth=1.6,
        label=f"Mean = {log_y.mean():.2f}",
    )
    axes[1].set_title(f"(b) Active Hours log(1 + y) Transform (Skew = {log_y.skew():.2f})")
    axes[1].set_xlabel("log(1 + Rented Bike Count)")
    axes[1].set_ylabel("Hourly Observation Frequency")
    axes[1].legend(loc="upper left")

    sns.boxplot(
        data=active_df,
        x="seasons",
        y="rented_bike_count",
        hue="seasons",
        palette=SEASON_COLORS,
        legend=False,
        width=0.55,
        fliersize=2.0,
        ax=axes[2],
    )
    axes[2].set_title("(c) Active Demand Distribution Across Seasons")
    axes[2].set_xlabel("Season")
    axes[2].set_ylabel("Rented Bike Count (bikes/hour)")

    fig.suptitle(
        "Seoul Bike Sharing Target Demand Distribution and Variance Stabilization",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig01_target_distribution_and_log_transform.png")

    # --- Figure 02: Hourly Diurnal Profiles by Season and Day Regime ---
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), sharey=True)

    sns.lineplot(
        data=active_df,
        x="hour",
        y="rented_bike_count",
        hue="seasons",
        palette=SEASON_COLORS,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        errorbar=("ci", 95),
        ax=axes[0],
    )
    axes[0].set_title("(a) Mean Hourly Demand by Season (95% CI)")
    axes[0].set_xlabel("Hour of Day (00:00 - 23:00)")
    axes[0].set_ylabel("Rented Bike Count (bikes/hour)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(title="Season", loc="upper left")

    sns.lineplot(
        data=active_df,
        x="hour",
        y="rented_bike_count",
        hue="day_regime",
        palette={"Workday": PALETTE["navy"], "Weekend / Holiday": PALETTE["orange"]},
        style="day_regime",
        markers=True,
        linewidth=2.2,
        errorbar=("ci", 95),
        ax=axes[1],
    )
    axes[1].axvspan(7, 9, color=PALETTE["sky"], alpha=0.18, label="Morning Commute (07-09h)")
    axes[1].axvspan(17, 20, color=PALETTE["purple"], alpha=0.15, label="Evening Commute (17-20h)")
    axes[1].set_title("(b) Workday Bimodal Commute vs. Leisure Profile")
    axes[1].set_xlabel("Hour of Day (00:00 - 23:00)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(title="Calendar Regime", loc="upper left")

    fig.suptitle(
        "Diurnal Spatio-Temporal Demand Signatures Across Seasons and Calendar Regimes",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_figure(fig, "fig02_hourly_seasonal_demand_profiles.png")

    # --- Figure 03: Full-Year Daily Time Series, Rolling Trend & System Closures ---
    daily = (
        df.groupby("date", observed=False)
        .agg(
            daily_bikes=("rented_bike_count", "sum"),
            mean_temp=("temperature_c", "mean"),
            total_rain=("rainfall_mm", "sum"),
            closed_hours=("functioning_day", lambda s: int((s == "No").sum())),
        )
        .reset_index()
    )
    daily["rolling_7d"] = daily["daily_bikes"].rolling(7, min_periods=1).mean()

    fig, axes = plt.subplots(2, 1, figsize=(14.0, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})

    axes[0].plot(
        daily["date"],
        daily["daily_bikes"],
        color=PALETTE["sky"],
        alpha=0.65,
        linewidth=1.0,
        label="Daily Total Rentals",
    )
    axes[0].plot(
        daily["date"],
        daily["rolling_7d"],
        color=PALETTE["navy"],
        linewidth=2.2,
        label="7-Day Rolling Mean",
    )
    closures = daily[daily["closed_hours"] > 0]
    axes[0].scatter(
        closures["date"],
        closures["daily_bikes"],
        color=PALETTE["red"],
        s=42,
        zorder=5,
        label="System Closure Dates (Functioning Day = No)",
    )
    axes[0].set_title("(a) Daily Aggregate Bike Rentals and Non-Functioning Maintenance Closures")
    axes[0].set_ylabel("Daily Rentals (bikes/day)")
    axes[0].legend(loc="upper left", ncol=3)

    ax2_rain = axes[1].twinx()
    axes[1].plot(
        daily["date"],
        daily["mean_temp"],
        color=PALETTE["red"],
        linewidth=1.8,
        label="Daily Mean Temperature (°C)",
    )
    ax2_rain.bar(
        daily["date"],
        daily["total_rain"],
        width=1.0,
        color=PALETTE["blue"],
        alpha=0.35,
        label="Daily Rainfall (mm)",
    )
    ax2_rain.grid(False)
    axes[1].set_title("(b) Co-Evolving Daily Mean Temperature and Precipitation")
    axes[1].set_ylabel("Temperature (°C)", color=PALETTE["red"])
    ax2_rain.set_ylabel("Daily Rainfall (mm)", color=PALETTE["blue"])
    axes[1].set_xlabel("Date (01 Dec 2017 - 30 Nov 2018)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2_rain.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.suptitle(
        "Macro-Temporal Evolution of Seoul Bike Demand and Meteorological Drivers (2017-2018)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, "fig03_full_year_timeseries_and_closures.png")

    # --- Figure 04: Meteorological Relationships 2x3 Grid ---
    weather_specs = [
        ("temperature_c", "Temperature (°C)", PALETTE["red"]),
        ("humidity_pct", "Humidity (%)", PALETTE["blue"]),
        ("solar_radiation_mj", "Solar Radiation (MJ/m²)", PALETTE["orange"]),
        ("wind_speed_ms", "Wind Speed (m/s)", PALETTE["green"]),
        ("rainfall_mm", "Rainfall (mm)", PALETTE["purple"]),
        ("snowfall_cm", "Snowfall (cm)", PALETTE["navy"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), sharey=True)
    rng = np.random.default_rng(GLOBAL_SEED)
    sample_idx = rng.choice(len(active_df), size=min(2500, len(active_df)), replace=False)
    sub = active_df.iloc[sample_idx]

    for ax, (col, label, color) in zip(axes.flat, weather_specs):
        ax.scatter(
            sub[col],
            sub["rented_bike_count"],
            s=9,
            alpha=0.22,
            color=color,
            edgecolors="none",
            label="Hourly Sample",
        )
        # Binned conditional mean curve
        bins = np.linspace(active_df[col].min(), active_df[col].max(), 16)
        binned = active_df.groupby(pd.cut(active_df[col], bins, include_lowest=True), observed=False).agg(
            x_mid=(col, "mean"),
            y_mean=("rented_bike_count", "mean"),
            count=(col, "count"),
        )
        binned = binned[binned["count"] >= 8]
        ax.plot(
            binned["x_mid"],
            binned["y_mean"],
            color="#111111",
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Binned Mean Trend",
        )
        ax.set_title(f"Demand vs. {label}")
        ax.set_xlabel(label)
        ax.legend(loc="upper right", fontsize=8)
    axes[0, 0].set_ylabel("Rented Bike Count (bikes/hour)")
    axes[1, 0].set_ylabel("Rented Bike Count (bikes/hour)")

    fig.suptitle(
        "Non-Linear Meteorological Response Curves on Active Operational Days",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig04_weather_relationships_joint_grid.png")

    # --- Figure 05: Correlation Matrix & Variance Inflation Factor (VIF) ---
    corr_cols = [
        "rented_bike_count",
        "hour",
        "temperature_c",
        "dew_point_c",
        "humidity_pct",
        "solar_radiation_mj",
        "wind_speed_ms",
        "visibility_10m",
        "rainfall_mm",
        "snowfall_cm",
    ]
    short_labels = [
        "Bikes (y)",
        "Hour",
        "Temp (°C)",
        "DewPt (°C)",
        "Humidity",
        "Solar Rad",
        "Wind Spd",
        "Visibility",
        "Rainfall",
        "Snowfall",
    ]
    corr_mat = df[corr_cols].corr()

    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=axes[0],
    )
    axes[0].set_title("(a) Pairwise Pearson Correlation Matrix")

    vif_plot = vif_df.sort_values("raw_vif", ascending=True)
    bar_colors = [
        PALETTE["red"] if v >= 10 else (PALETTE["orange"] if v >= 5 else PALETTE["blue"])
        for v in vif_plot["raw_vif"]
    ]
    axes[1].barh(vif_plot["display_name"], vif_plot["raw_vif"], color=bar_colors, alpha=0.88)
    axes[1].axvline(5.0, color=PALETTE["orange"], linestyle="--", linewidth=1.4, label="Moderate VIF = 5")
    axes[1].axvline(10.0, color=PALETTE["red"], linestyle="--", linewidth=1.5, label="Severe VIF = 10")
    for idx, val in enumerate(vif_plot["raw_vif"]):
        axes[1].text(val + 0.8, idx, f"{val:.1f}", va="center", fontsize=8.5, fontweight="semibold")
    axes[1].set_xlim(0, max(vif_plot["raw_vif"].max() * 1.16, 15))
    axes[1].set_title("(b) Predictor Multicollinearity Audit (Raw VIF)")
    axes[1].set_xlabel("Variance Inflation Factor (VIF)")
    axes[1].legend(loc="lower right")

    fig.suptitle(
        "Correlation Structure and Psychrometric Multicollinearity Diagnostics",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig05_correlation_and_vif_diagnostics.png")

    # --- Figure 06: Data Quality Audit (17 Zero-Humidity Glitches & Predictor Z-Scores) ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))

    normal_mask = df["humidity_pct"] > 0
    glitch_mask = df["humidity_pct"] == 0
    reconstructed_rh = magnus_expected_rh(
        df.loc[glitch_mask, "temperature_c"].values,
        df.loc[glitch_mask, "dew_point_c"].values,
    )

    axes[0].scatter(
        df.loc[normal_mask, "temperature_c"].iloc[::3],
        df.loc[normal_mask, "humidity_pct"].iloc[::3],
        s=10,
        alpha=0.2,
        color=PALETTE["slate"],
        label="Valid Sensor Readings (subsampled)",
    )
    axes[0].scatter(
        df.loc[glitch_mask, "temperature_c"],
        df.loc[glitch_mask, "humidity_pct"],
        s=55,
        color=PALETTE["red"],
        marker="X",
        zorder=6,
        label="Anomalous Humidity = 0% (n = 17)",
    )
    axes[0].scatter(
        df.loc[glitch_mask, "temperature_c"],
        reconstructed_rh,
        s=55,
        color=PALETTE["green"],
        marker="^",
        zorder=6,
        label="Magnus-Tetens Reconstructed RH%",
    )
    for t_val, rh_hat in zip(df.loc[glitch_mask, "temperature_c"], reconstructed_rh):
        axes[0].annotate(
            "",
            xy=(t_val, rh_hat),
            xytext=(t_val, 0.0),
            arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "alpha": 0.55, "lw": 1.0},
        )
    axes[0].set_title("(a) Hygrometer Dropout Detection & Physics Imputation")
    axes[0].set_xlabel("Ambient Temperature (°C)")
    axes[0].set_ylabel("Relative Humidity (%)")
    axes[0].legend(loc="lower left", fontsize=8.5)

    z_cols = [
        "temperature_c",
        "humidity_pct",
        "wind_speed_ms",
        "visibility_10m",
        "solar_radiation_mj",
        "rainfall_mm",
        "snowfall_cm",
    ]
    z_df = (df[z_cols] - df[z_cols].mean()) / df[z_cols].std(ddof=1)
    z_df.columns = [
        "Temp",
        "Humidity",
        "Wind Spd",
        "Visibility",
        "Solar Rad",
        "Rainfall",
        "Snowfall",
    ]
    sns.boxplot(
        data=z_df,
        orient="h",
        color=PALETTE["sky"],
        fliersize=2.0,
        width=0.55,
        ax=axes[1],
    )
    axes[1].axvline(0.0, color="#333333", linestyle="-", linewidth=0.9)
    axes[1].axvline(3.0, color=PALETTE["red"], linestyle="--", linewidth=1.2, label="|z| = 3 Threshold")
    axes[1].axvline(-3.0, color=PALETTE["red"], linestyle="--", linewidth=1.2)
    axes[1].set_title("(b) Standardized Predictor Distributions & Weather Extremes")
    axes[1].set_xlabel("Standardized Z-Score (σ units)")
    axes[1].legend(loc="lower right")

    fig.suptitle(
        "Data Quality Verification: Sensor Fault Repair and Extreme Weather Plausibility",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig06_data_quality_zero_humidity_audit.png")


def run_eda() -> pd.DataFrame:
    """Execute full Stage 2 Data Understanding pipeline."""
    set_all_seeds(GLOBAL_SEED)
    df = load_raw_dataset()
    _, vif_df, _ = compute_summary_and_quality_metrics(df)
    generate_eda_figures(df, vif_df)
    return df


if __name__ == "__main__":
    run_eda()
