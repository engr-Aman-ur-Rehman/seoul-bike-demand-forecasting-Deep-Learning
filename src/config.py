"""Centralized configuration, file paths, and global constants.

Adheres to PROJECT_RULES.md:
- Global random seed fixed to 42.
- All inputs, models, 300-DPI figures, and CSV/JSON metrics resolved relative to PROJECT_ROOT.
"""

from pathlib import Path
from typing import Dict, List

GLOBAL_SEED: int = 42
FIGURE_DPI: int = 300
SEQUENCE_LENGTH: int = 24  # 24-hour diurnal lookback window

# Directory paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
INPUTS_DIR: Path = PROJECT_ROOT / "inputs"
RAW_DATA_PATH: Path = INPUTS_DIR / "SeoulBikeData.csv"
COURSEWORK_PDF_PATH: Path = INPUTS_DIR / "Deep_Learning Assignment_Coursework.pdf"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
APP_DIR: Path = PROJECT_ROOT / "app"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
OVERLEAF_DIR: Path = DOCS_DIR / "overleaf"

# Dataset encoding & raw column mapping (SeoulBikeData.csv uses cp1252 degree symbol)
CSV_ENCODING: str = "cp1252"

RAW_TO_CLEAN_COLUMNS: Dict[str, str] = {
    "Date": "date_str",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature_c",
    "Humidity(%)": "humidity_pct",
    "Wind speed (m/s)": "wind_speed_ms",
    "Visibility (10m)": "visibility_10m",
    "Dew point temperature(°C)": "dew_point_c",
    "Solar Radiation (MJ/m2)": "solar_radiation_mj",
    "Rainfall(mm)": "rainfall_mm",
    "Snowfall (cm)": "snowfall_cm",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

CLEAN_TO_DISPLAY_LABELS: Dict[str, str] = {
    "rented_bike_count": "Rented Bike Count (bikes/hour)",
    "hour": "Hour of Day (0-23)",
    "temperature_c": "Temperature (°C)",
    "humidity_pct": "Humidity (%)",
    "wind_speed_ms": "Wind Speed (m/s)",
    "visibility_10m": "Visibility (10m)",
    "dew_point_c": "Dew Point Temperature (°C)",
    "solar_radiation_mj": "Solar Radiation (MJ/m²)",
    "rainfall_mm": "Rainfall (mm)",
    "snowfall_cm": "Snowfall (cm)",
    "dew_point_depression_c": "Dew Point Depression (°C)",
    "thermal_comfort_c": "Apparent Thermal Index (°C)",
}

SEASON_ORDER: List[str] = ["Winter", "Spring", "Summer", "Autumn"]

# Okabe-Ito colorblind-safe academic palette
PALETTE: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "navy": "#1B365D",
    "slate": "#4A5568",
    "grey": "#7F8C8D",
}

SEASON_COLORS: Dict[str, str] = {
    "Winter": "#0072B2",
    "Spring": "#009E73",
    "Summer": "#D55E00",
    "Autumn": "#E69F00",
}
