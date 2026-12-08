# Project Governance & Engineering Standards (`PROJECT_RULES.md`)

This document establishes mandatory engineering, statistical, and academic reporting standards for the **Seoul Bike Sharing Demand Forecasting** Deep Learning coursework (`CSI_7_DEL`, LSBU), adhering strictly to the **6-stage CRISP-DM** lifecycle.

---

## 1. Source of Truth & Directory Contract

- **Dataset**: `inputs/SeoulBikeData.csv` (`8,760` hourly records, `14` columns, `cp1252` character encoding, target variable: `Rented Bike Count`).
- **Folder Hierarchy**:
  - `inputs/` — Immutable raw dataset (`SeoulBikeData.csv`, never modified in place).
  - `src/` — Modular, reusable Python source packages (`config.py`, `utils.py`, `eda.py`, `preprocessing.py`, `models.py`, `train.py`, `evaluate.py`, `verify_deliverables.py`).
  - `models/` — Serialized PyTorch model checkpoints (`.pt`), fitted preprocessing pipelines (`.joblib`), and model registry metadata (`model_registry.json`).
  - `outputs/figures/` — Publication-ready **300 DPI** PNG figures (`fig01`–`fig14`).
  - `outputs/metrics/` — All statistical summaries, quality audits, training histories, ablation tables, bootstrap confidence intervals, and latency benchmarks in **CSV** and **JSON**.
  - `app/` — Production-structured **Flask** web application and JSON REST API for Stage 6 Deployment.
  - `tests/` — Automated `pytest` verification suite covering reproducibility, zero data leakage, 300-DPI figure metadata, structural zeros, and Flask endpoints.

---

## 2. Deterministic Reproducibility (`SEED = 42`)

1. **Global Seed Constant**: Every script, dataset split, DataLoader shuffle generator, weight initialization, bootstrap resample, and SHAP background sample MUST use `GLOBAL_SEED = 42`.
2. **Mandatory Seed Function**: All entry-point modules must invoke `src.utils.set_all_seeds(42)` prior to data partitioning or tensor allocation:
   - `os.environ["PYTHONHASHSEED"] = "42"`
   - `random.seed(42)`
   - `numpy.random.seed(42)`
   - `torch.manual_seed(42)` and `torch.cuda.manual_seed_all(42)`
   - `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`
   - `torch.Generator().manual_seed(42)` passed to every shuffled `DataLoader`.

---

## 3. Publication-Grade Figure Standards (`outputs/figures/`, `300 DPI`)

1. **Resolution & Format**: Every figure MUST be saved via `src.utils.save_figure()` as a lossless `.png` in `outputs/figures/` with `dpi=300` and `bbox_inches="tight"`.
2. **Academic Typography & Clarity**:
   - Every chart/subplot MUST have a descriptive title, explicit axis labels including physical units (e.g., `Temperature (°C)`, `Rented Bike Count (bikes/hour)`), legible tick sizes (`>= 9 pt`), and non-overlapping legends.
   - Use a consistent colorblind-safe academic palette (Okabe-Ito) suitable for both digital PDF viewing and grayscale printing in Overleaf.

---

## 4. Structured Metrics & Summary Exports (`outputs/metrics/`)

1. **No Unlogged Numbers**: Every numerical result cited in the academic report or presentation MUST originate from a machine-readable `.csv` or `.json` file written to `outputs/metrics/` via `src.utils.save_metrics()`.
2. **Statistical Rigor**: Test-set comparisons MUST report multiple complementary regression metrics (**RMSE**, **MAE**, **$R^2$**, **MedAE**, **sMAPE**) alongside **95% Paired Bootstrap Confidence Intervals** (`1,000` resamples, `seed=42`).

---

## 5. Strict Data Hygiene & Modelling Integrity

1. **Zero Data Leakage**: Dataset partitioning into **Train**, **Validation**, and **Test** sets (Intra-Month Contiguous Chronological Block Split: Days `1–21` Train, `22–25` Val, `26–end` Test) MUST occur **before** fitting any `StandardScaler`, `OneHotEncoder`, or target statistics.
2. **Physics-Informed Cleaning**:
   - The `17` `Humidity(%) == 0` hygrometer sensor dropouts MUST be reconstructed row-locally using the Magnus-Tetens psychrometric equation from valid `Temperature(°C)` and `Dew point temperature(°C)` readings.
   - The `295` `Functioning Day == "No"` system maintenance closures (where `Rented Bike Count == 0` deterministically) MUST be handled via an explicit operational gate ($\hat{y} = 0$ when `Functioning Day == "No"`).
3. **Code Quality**: All modules MUST use **PyTorch** (`torch.nn.Module`), type hints, clear docstrings, and modular separation of concerns without global mutable state.
