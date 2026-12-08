"""Shared reproducibility, publication plotting (300 DPI), and metric export utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import FIGURES_DIR, FIGURE_DPI, GLOBAL_SEED, METRICS_DIR


def ensure_directories() -> None:
    """Ensure all required output directories exist."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for exact reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_torch_generator(seed: int = GLOBAL_SEED) -> torch.Generator:
    """Return a seeded PyTorch generator for deterministic DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def configure_academic_plot_style() -> None:
    """Apply clean, high-contrast, Overleaf-ready Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.dpi": FIGURE_DPI,
            "savefig.dpi": FIGURE_DPI,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "semibold",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, filename: str, close: bool = True) -> Path:
    """Save a Matplotlib figure as a 300-DPI PNG in outputs/figures/."""
    ensure_directories()
    if not filename.endswith(".png"):
        filename = f"{filename}.png"
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return out_path


def _json_default(obj: Any) -> Any:
    """Serialize NumPy and Path objects cleanly to JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_metrics_df(df: pd.DataFrame, stem: str, include_json: bool = True) -> Path:
    """Export a DataFrame to outputs/metrics/<stem>.csv (and optionally .json)."""
    ensure_directories()
    csv_path = METRICS_DIR / f"{stem}.csv"
    df.to_csv(csv_path, index=False)
    if include_json:
        json_path = METRICS_DIR / f"{stem}.json"
        records = df.to_dict(orient="records")
        json_path.write_text(
            json.dumps(records, indent=2, default=_json_default), encoding="utf-8"
        )
    return csv_path


def save_metrics_json(data: Union[Dict[str, Any], list], stem: str) -> Path:
    """Export structured metadata or metrics dictionary to outputs/metrics/<stem>.json."""
    ensure_directories()
    json_path = METRICS_DIR / f"{stem}.json"
    json_path.write_text(
        json.dumps(data, indent=2, default=_json_default), encoding="utf-8"
    )
    return json_path
