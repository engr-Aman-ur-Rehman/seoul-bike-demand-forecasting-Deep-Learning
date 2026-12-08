r"""Stage 6 (Deployment): Flask Web Application & REST API Server.

Run locally:
    .\.venv\Scripts\python.exe -m app.app
"""

from __future__ import annotations

import io
from typing import Optional

import pandas as pd
from flask import Flask, jsonify, render_template, request

from app.inference import DemandForecasterService, InputValidationError
from src.config import CSV_ENCODING, GLOBAL_SEED, MODELS_DIR

PRESET_SCENARIOS = [
    {
        "id": "autumn_evening_rush",
        "label": "Autumn Workday Evening Peak (18:00)",
        "payload": {
            "date": "2018-10-15",
            "hour": 18,
            "temperature_c": 16.8,
            "humidity_pct": 52,
            "wind_speed_ms": 1.6,
            "visibility_10m": 1950,
            "dew_point_c": 6.9,
            "solar_radiation_mj": 0.08,
            "rainfall_mm": 0.0,
            "snowfall_cm": 0.0,
            "seasons": "Autumn",
            "holiday": "No Holiday",
            "functioning_day": "Yes",
        },
    },
    {
        "id": "summer_warm_commute",
        "label": "Summer Morning Commute (08:00)",
        "payload": {
            "date": "2018-06-12",
            "hour": 8,
            "temperature_c": 22.4,
            "humidity_pct": 58,
            "wind_speed_ms": 1.4,
            "visibility_10m": 1820,
            "dew_point_c": 13.7,
            "solar_radiation_mj": 1.45,
            "rainfall_mm": 0.0,
            "snowfall_cm": 0.0,
            "seasons": "Summer",
            "holiday": "No Holiday",
            "functioning_day": "Yes",
        },
    },
    {
        "id": "winter_freezing_night",
        "label": "Winter Sub-Zero Night (02:00)",
        "payload": {
            "date": "2018-01-11",
            "hour": 2,
            "temperature_c": -11.5,
            "humidity_pct": 44,
            "wind_speed_ms": 3.2,
            "visibility_10m": 2000,
            "dew_point_c": -21.3,
            "solar_radiation_mj": 0.0,
            "rainfall_mm": 0.0,
            "snowfall_cm": 1.2,
            "seasons": "Winter",
            "holiday": "No Holiday",
            "functioning_day": "Yes",
        },
    },
    {
        "id": "spring_heavy_rain",
        "label": "Spring Heavy Rain Holiday (15:00)",
        "payload": {
            "date": "2018-05-05",
            "hour": 15,
            "temperature_c": 15.2,
            "humidity_pct": 93,
            "wind_speed_ms": 2.9,
            "visibility_10m": 420,
            "dew_point_c": 14.1,
            "solar_radiation_mj": 0.18,
            "rainfall_mm": 9.5,
            "snowfall_cm": 0.0,
            "seasons": "Spring",
            "holiday": "Holiday",
            "functioning_day": "Yes",
        },
    },
    {
        "id": "maintenance_closure",
        "label": "System Maintenance Closure (Functioning=No)",
        "payload": {
            "date": "2018-10-09",
            "hour": 14,
            "temperature_c": 18.0,
            "humidity_pct": 48,
            "wind_speed_ms": 1.8,
            "visibility_10m": 2000,
            "dew_point_c": 6.8,
            "solar_radiation_mj": 2.1,
            "rainfall_mm": 0.0,
            "snowfall_cm": 0.0,
            "seasons": "Autumn",
            "holiday": "Holiday",
            "functioning_day": "No",
        },
    },
]


def create_app(service: Optional[DemandForecasterService] = None) -> Flask:
    """Application factory creating configured Flask app instance."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    forecaster = service or DemandForecasterService(MODELS_DIR)
    app.config["FORECASTER"] = forecaster

    @app.get("/")
    def index():
        svc: DemandForecasterService = app.config["FORECASTER"]
        default_result = svc.predict_single(PRESET_SCENARIOS[0]["payload"])
        return render_template(
            "index.html",
            registry=svc.registry,
            presets=PRESET_SCENARIOS,
            initial_payload=PRESET_SCENARIOS[0]["payload"],
            initial_result=default_result,
        )

    @app.get("/api/health")
    def health():
        svc: DemandForecasterService = app.config["FORECASTER"]
        champ = svc.registry["champion_overall_dl"]
        return jsonify(
            {
                "status": "ok",
                "seed": GLOBAL_SEED,
                "champion_overall_dl": champ,
                "champion_tabular_dl": svc.registry["champion_tabular_dl"],
                "champion_sequence_dl": svc.registry["champion_sequence_dl"],
                "champion_metrics": svc.registry["models"][champ],
                "loaded_pytorch_models": list(svc.pytorch_models.keys()),
            }
        )

    @app.post("/api/predict")
    def api_predict():
        svc: DemandForecasterService = app.config["FORECASTER"]
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Invalid or missing JSON request body."}), 400
        try:
            result = svc.predict_single(payload)
            return jsonify(result), 200
        except InputValidationError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/predict_batch")
    def api_predict_batch():
        svc: DemandForecasterService = app.config["FORECASTER"]
        try:
            if "file" in request.files and request.files["file"].filename:
                raw_bytes = request.files["file"].read()
                try:
                    text = raw_bytes.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw_bytes.decode(CSV_ENCODING)
                df_in = pd.read_csv(io.StringIO(text))
            else:
                body = request.get_json(silent=True) or {}
                if body.get("use_sample_72h", True):
                    df_in = pd.read_csv(MODELS_DIR / "sample_test_72h.csv")
                else:
                    raise InputValidationError("Provide a CSV file or set use_sample_72h=true.")

            batch_out = svc.predict_batch_dataframe(df_in)
            return jsonify(batch_out), 200
        except InputValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover
            return jsonify({"error": f"Batch processing failed: {exc}"}), 400

    return app


if __name__ == "__main__":
    flask_app = create_app()
    flask_app.run(host="127.0.0.1", port=5000, debug=False)
