"""Production Inference Engine for Stage 6 Flask Deployment.

Loads serialized preprocessor, PyTorch checkpoints (.pt), classical baselines,
and calibrated conformal prediction intervals from models/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import (
    MODELS_DIR,
    RAW_TO_CLEAN_COLUMNS,
    SEASON_ORDER,
    SEQUENCE_LENGTH,
)
from src.models import build_model_by_name
from src.preprocessing import BikeSequenceDataset, engineer_features_from_clean_df


class InputValidationError(ValueError):
    """Raised when an incoming prediction payload violates schema or domain bounds."""


def classify_rebalancing_tier(pred_bikes: float, is_functioning: bool) -> Dict[str, str]:
    """Translate predicted hourly demand into actionable Ddareungi fleet dispatch guidance."""
    if not is_functioning:
        return {
            "tier_code": "TIER_0_CLOSED",
            "tier_label": "Tier 0 — System Closure (Maintenance)",
            "badge_class": "badge-closed",
            "action": "Rental kiosks offline (Functioning Day = No). Suspend rebalancing trucks and route fleet to depot inspection.",
        }
    if pred_bikes < 300:
        return {
            "tier_code": "TIER_1_LOW",
            "tier_label": "Tier 1 — Low / Nocturnal Baseline",
            "badge_class": "badge-low",
            "action": "Maintain minimal standby crew (1 van/district); perform opportunistic battery/brake checks.",
        }
    if pred_bikes < 900:
        return {
            "tier_code": "TIER_2_MODERATE",
            "tier_label": "Tier 2 — Standard Urban Circulation",
            "badge_class": "badge-moderate",
            "action": "Execute standard scheduled dock balancing between residential zones and commercial corridors.",
        }
    if pred_bikes < 1600:
        return {
            "tier_code": "TIER_3_HIGH",
            "tier_label": "Tier 3 — Proactive Commuter / Leisure Restocking",
            "badge_class": "badge-high",
            "action": "Pre-position 70% dock capacity near Seoul Metro exits 45 minutes prior to target hour.",
        }
    return {
        "tier_code": "TIER_4_SURGE",
        "tier_label": "Tier 4 — Peak Surge Dispatch Alert",
        "badge_class": "badge-surge",
        "action": "Activate full truck rebalancing fleet; high dock stockout risk at transit hubs and Han River parks.",
    }


class DemandForecasterService:
    """Thread-safe model loader and inference service for single-hour & 24h sequence calls."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.device = torch.device("cpu")

        prep_bundle = joblib.load(self.models_dir / "preprocessor.joblib")
        self.preprocessor = prep_bundle["preprocessor"]
        self.feature_names: List[str] = prep_bundle["feature_names"]
        self.seq_len: int = int(prep_bundle["sequence_length"])

        self.registry: Dict[str, Any] = json.loads(
            (self.models_dir / "model_registry.json").read_text(encoding="utf-8")
        )
        self.baselines: Dict[str, Any] = joblib.load(self.models_dir / "baselines.joblib")

        self.pytorch_models: Dict[str, torch.nn.Module] = {}
        for m_name, fname in [
            ("DeepMLP", "deep_mlp.pt"),
            ("TabularResNet", "tabular_resnet.pt"),
            ("StackedLSTM", "stacked_lstm.pt"),
            ("CNNLSTMAttention", "cnn_lstm_attention.pt"),
        ]:
            ckpt = torch.load(
                self.models_dir / fname, map_location=self.device, weights_only=True
            )
            mod = build_model_by_name(
                m_name,
                input_dim=int(ckpt["input_dim"]),
                dropout=float(ckpt.get("dropout", 0.15)),
            )
            mod.load_state_dict(ckpt["state_dict"])
            mod.eval()
            self.pytorch_models[m_name] = mod

    @staticmethod
    def _parse_date_flexible(date_val: str) -> str:
        """Accept either dd/MM/yyyy or ISO yyyy-MM-dd and normalize to dd/MM/yyyy."""
        s = str(date_val).strip()
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                dt = pd.to_datetime(s, format=fmt)
                return dt.strftime("%d/%m/%Y")
            except ValueError:
                continue
        raise InputValidationError(
            f"Invalid date '{date_val}'. Expected 'YYYY-MM-DD' or 'DD/MM/YYYY'."
        )

    def validate_and_normalize_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validate types, required keys, and meteorological bounds."""
        if not isinstance(payload, dict):
            raise InputValidationError("Request JSON payload must be an object.")

        required = [
            "date",
            "hour",
            "temperature_c",
            "humidity_pct",
            "wind_speed_ms",
            "visibility_10m",
            "solar_radiation_mj",
            "rainfall_mm",
            "snowfall_cm",
            "seasons",
            "holiday",
            "functioning_day",
        ]
        missing = [k for k in required if k not in payload or payload[k] in (None, "")]
        if missing:
            raise InputValidationError(f"Missing required fields: {', '.join(missing)}")

        date_str = self._parse_date_flexible(str(payload["date"]))

        try:
            hour = int(payload["hour"])
            temp_c = float(payload["temperature_c"])
            rh = float(payload["humidity_pct"])
            wind = float(payload["wind_speed_ms"])
            vis = float(payload["visibility_10m"])
            solar = float(payload["solar_radiation_mj"])
            rain = float(payload["rainfall_mm"])
            snow = float(payload["snowfall_cm"])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"Numeric conversion failed: {exc}") from exc

        if not (0 <= hour <= 23):
            raise InputValidationError("hour must be between 0 and 23.")
        if not (-40.0 <= temp_c <= 50.0):
            raise InputValidationError("temperature_c must be between -40 and 50 °C.")
        if not (0.0 <= rh <= 100.0):
            raise InputValidationError("humidity_pct must be between 0 and 100 %.")
        if not (0.0 <= wind <= 30.0):
            raise InputValidationError("wind_speed_ms must be between 0 and 30 m/s.")
        if not (1.0 <= vis <= 2000.0):
            raise InputValidationError("visibility_10m must be between 1 and 2000 (10m units).")
        if not (0.0 <= solar <= 6.0):
            raise InputValidationError("solar_radiation_mj must be between 0 and 6 MJ/m².")
        if not (0.0 <= rain <= 200.0):
            raise InputValidationError("rainfall_mm must be between 0 and 200 mm.")
        if not (0.0 <= snow <= 100.0):
            raise InputValidationError("snowfall_cm must be between 0 and 100 cm.")

        seasons = str(payload["seasons"]).strip()
        if seasons not in SEASON_ORDER:
            raise InputValidationError(f"seasons must be one of {SEASON_ORDER}.")

        holiday = str(payload["holiday"]).strip()
        if holiday not in ("No Holiday", "Holiday"):
            raise InputValidationError("holiday must be 'No Holiday' or 'Holiday'.")

        func_day = str(payload["functioning_day"]).strip()
        if func_day not in ("Yes", "No"):
            raise InputValidationError("functioning_day must be 'Yes' or 'No'.")

        # Dew point: use provided value or psychrometric Magnus approximation if omitted
        if "dew_point_c" in payload and payload["dew_point_c"] not in (None, ""):
            try:
                dew_c = float(payload["dew_point_c"])
            except (TypeError, ValueError) as exc:
                raise InputValidationError("dew_point_c must be numeric.") from exc
            if not (-50.0 <= dew_c <= 45.0):
                raise InputValidationError("dew_point_c must be between -50 and 45 °C.")
        else:
            rh_eff = max(rh, 5.0)
            gamma = np.log(rh_eff / 100.0) + (17.625 * temp_c) / (243.04 + temp_c)
            dew_c = float((243.04 * gamma) / (17.625 - gamma))

        selected_model = str(payload.get("model_name", self.registry["champion_tabular_dl"]))
        if selected_model not in ("TabularResNet", "DeepMLP", "HistGradientBoosting", "RidgeRegression"):
            selected_model = self.registry["champion_tabular_dl"]

        return {
            "date_str": date_str,
            "hour": hour,
            "temperature_c": temp_c,
            "humidity_pct": rh,
            "wind_speed_ms": wind,
            "visibility_10m": vis,
            "dew_point_c": dew_c,
            "solar_radiation_mj": solar,
            "rainfall_mm": rain,
            "snowfall_cm": snow,
            "seasons": seasons,
            "holiday": holiday,
            "functioning_day": func_day,
            "selected_model": selected_model,
        }

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run validated single-hour inference and return prediction, interval, and tier."""
        t0 = time.perf_counter()
        clean_row = self.validate_and_normalize_payload(payload)
        selected_model = clean_row.pop("selected_model")
        sensor_repaired = clean_row["humidity_pct"] <= 0.0

        df_one = pd.DataFrame([clean_row])
        df_eng = engineer_features_from_clean_df(df_one)
        x_trans = self.preprocessor.transform(df_eng).astype(np.float32)
        is_func = bool(clean_row["functioning_day"] == "Yes")

        consensus: Dict[str, float] = {}
        with torch.no_grad():
            x_t = torch.tensor(x_trans, dtype=torch.float32, device=self.device)
            for m_name in ("TabularResNet", "DeepMLP"):
                z = float(torch.clamp(self.pytorch_models[m_name](x_t), 0.0, 9.0).item())
                consensus[m_name] = round(float(np.expm1(z)) if is_func else 0.0, 1)

        for b_name in ("HistGradientBoosting", "RidgeRegression"):
            z_b = float(np.clip(self.baselines[b_name].predict(x_trans)[0], 0.0, 9.0))
            consensus[b_name] = round(float(np.expm1(z_b)) if is_func else 0.0, 1)

        primary_pred = consensus[selected_model]
        q90 = float(self.registry["conformal_q90_intervals"].get(selected_model, 220.0))
        low_90 = round(max(0.0, primary_pred - q90), 1) if is_func else 0.0
        high_90 = round(primary_pred + q90, 1) if is_func else 0.0
        tier = classify_rebalancing_tier(primary_pred, is_functioning=is_func)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "selected_model": selected_model,
            "predicted_bikes": int(round(primary_pred)),
            "predicted_bikes_exact": primary_pred,
            "interval_90": [int(round(low_90)), int(round(high_90))],
            "conformal_halfwidth": round(q90, 1),
            "is_functioning": is_func,
            "humidity_sensor_repaired": sensor_repaired,
            "effective_humidity_pct": round(float(df_eng["humidity_pct"].iloc[0]), 2),
            "rebalancing": tier,
            "model_consensus": consensus,
            "latency_ms": latency_ms,
        }

    def predict_batch_dataframe(self, df_raw_or_clean: pd.DataFrame) -> Dict[str, Any]:
        """Run 24h sequence model (CNNLSTMAttention) & TabularResNet on an uploaded CSV."""
        t0 = time.perf_counter()
        df = df_raw_or_clean.copy()
        df = df.rename(columns=RAW_TO_CLEAN_COLUMNS)

        required_cols = {
            "date_str",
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
        }
        missing = sorted(required_cols - set(df.columns))
        if missing:
            raise InputValidationError(
                f"Uploaded CSV is missing required columns: {', '.join(missing)}"
            )
        if len(df) < 1:
            raise InputValidationError("Uploaded CSV contains 0 rows.")

        df["date_str"] = df["date_str"].apply(self._parse_date_flexible)
        df["date"] = pd.to_datetime(df["date_str"], format="%d/%m/%Y")
        df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"].astype(int), unit="h")
        df = df.sort_values("timestamp").reset_index(drop=True)

        has_ground_truth = "rented_bike_count" in df.columns
        y_dummy = (
            df["rented_bike_count"].to_numpy(dtype=np.float32)
            if has_ground_truth
            else np.zeros(len(df), dtype=np.float32)
        )

        df_eng = engineer_features_from_clean_df(df)
        x_trans = self.preprocessor.transform(df_eng).astype(np.float32)
        func_arr = df_eng["is_functioning"].to_numpy(dtype=np.float32)

        seq_ds = BikeSequenceDataset(
            x_trans,
            y_dummy,
            func_arr,
            np.arange(len(df)),
            seq_len=self.seq_len,
        )

        with torch.no_grad():
            x_seq_t = seq_ds.x_seq.to(self.device)
            z_seq, attn_w = self.pytorch_models["CNNLSTMAttention"].forward_with_attention(
                x_seq_t
            )
            pred_seq = (torch.expm1(torch.clamp(z_seq, 0.0, 9.0)).cpu().numpy()) * func_arr

            x_tab_t = torch.tensor(x_trans, dtype=torch.float32, device=self.device)
            z_tab = self.pytorch_models["TabularResNet"](x_tab_t)
            pred_tab = (torch.expm1(torch.clamp(z_tab, 0.0, 9.0)).cpu().numpy()) * func_arr

        q90_seq = float(self.registry["conformal_q90_intervals"]["CNNLSTMAttention"])
        records = []
        for i, row in df.iterrows():
            p_s = float(pred_seq[i])
            p_t = float(pred_tab[i])
            is_f = bool(func_arr[i] > 0.5)
            rec: Dict[str, Any] = {
                "timestamp": row["timestamp"].strftime("%Y-%m-%d %H:%M"),
                "hour": int(row["hour"]),
                "temperature_c": round(float(row["temperature_c"]), 1),
                "rainfall_mm": round(float(row["rainfall_mm"]), 1),
                "functioning_day": str(row["functioning_day"]),
                "pred_cnn_lstm_attn": int(round(p_s)),
                "pred_tabular_resnet": int(round(p_t)),
                "low_90": int(round(max(0.0, p_s - q90_seq))) if is_f else 0,
                "high_90": int(round(p_s + q90_seq)) if is_f else 0,
                "tier": classify_rebalancing_tier(p_s, is_f)["tier_label"],
            }
            if has_ground_truth:
                rec["actual_bikes"] = int(round(float(y_dummy[i])))
            records.append(rec)

        summary: Dict[str, Any] = {
            "row_count": len(df),
            "has_ground_truth": has_ground_truth,
            "mean_predicted_seq": round(float(np.mean(pred_seq)), 1),
            "peak_predicted_seq": int(round(float(np.max(pred_seq)))),
            "mean_terminal_attention_weight": round(float(attn_w[:, -1].mean().item()), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if has_ground_truth:
            summary["seq_rmse"] = round(
                float(np.sqrt(np.mean((y_dummy - pred_seq) ** 2))), 2
            )
            summary["seq_mae"] = round(float(np.mean(np.abs(y_dummy - pred_seq))), 2)
            summary["tab_rmse"] = round(
                float(np.sqrt(np.mean((y_dummy - pred_tab) ** 2))), 2
            )

        return {"summary": summary, "records": records}
