# Seoul Bike Sharing Demand Forecasting — Deep Learning (`CSI_7_DEL`)

End-to-end **6-Stage CRISP-DM** Deep Learning codebase in **PyTorch** and **Flask** for forecasting hourly public bicycle rental demand across Seoul's *Ddareungi* network (`N = 8,760` hourly observations, `GLOBAL_SEED = 42`).

---

## Key Highlights

- **Physics-Informed Data Hygiene (Zero Data Leakage)**:
  - Reconstructs all `17` `Humidity(%) == 0` hygrometer sensor dropouts row-locally via the Magnus-Tetens psychrometric equation before pruning collinear dew-point features (`max VIF` reduced from `115.69` to `2.53`).
  - Enforces an **Intra-Month Contiguous Chronological Block Split** (Days `1–21` Train = `6,048` h; Days `22–25` Val = `1,152` h; Days `26–end` Test = `1,560` h) prior to fitting `StandardScaler` and `OneHotEncoder`.
  - Applies an exact operational domain gate ($\hat{y} = 0$ when `Functioning Day == "No"`).
- **Four PyTorch Neural Architectures + Three Classical Benchmarks**:
  - Tabular Feedforward Models: `DeepMLP` and `TabularResNet`.
  - 24-Hour Causal Sequence Models: `StackedLSTM` and `CNNLSTMAttention` (`Conv1d` + `BiLSTM` + Bahdanau Temporal Attention).
  - Classical Baselines: `SeasonalNaive`, `RidgeRegression`, and `HistGradientBoosting`.
- **Rigorous Evaluation & Explainable AI (XAI)**:
  - `1,000`-resample paired bootstrap **95% Confidence Intervals**, 90% split-conformal prediction intervals, regime slice error audits (rush-hour, rainfall, seasons), **SHAP** feature attributions, and temporal lag attention profiles.
- **Stage 6 Production Deployment**:
  - Interactive **Flask** web dashboard and JSON REST API (`/api/health`, `/api/predict`, `/api/predict_batch`) with schema bounds validation, automatic `0%` humidity sensor repair, and fleet rebalancing tier recommendations.

---

## Held-Out Test Set Benchmark (`N = 1,560` Hours, `SEED = 42`)

| Rank | Model | Family | Test RMSE (95% CI) | Test MAE | Test MedAE | Test $R^2$ | 90% Conformal Coverage |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **`StackedLSTM` (24h)** | PyTorch Recurrent DL | **185.46** `[167.71, 204.43]` | **108.30** | 64.10 | **0.9088** | 90.67% |
| **2** | **`CNNLSTMAttention` (24h)** | PyTorch Hybrid DL | **185.58** `[169.54, 203.26]` | 109.57 | **59.45** | **0.9087** | 90.41% |
| **3** | **`DeepMLP`** | PyTorch Feedforward DL | 194.43 `[179.28, 210.81]` | 122.25 | 71.49 | 0.8998 | 91.34% |
| 4 | `HistGradientBoosting` | Tree Ensemble Baseline | 195.62 `[179.38, 212.70]` | 115.22 | 59.24 | 0.8986 | 89.88% |
| 5 | `TabularResNet` | PyTorch Residual DL | 202.40 `[182.84, 224.35]` | 125.27 | 75.67 | 0.8914 | 94.11% |
| 6 | `RidgeRegression` | Linear Baseline | 349.02 `[328.47, 369.77]` | 223.53 | 121.36 | 0.6771 | 88.29% |
| 7 | `SeasonalNaive` | Heuristic Baseline | 418.90 `[390.32, 449.62]` | 263.64 | 149.91 | 0.5349 | 88.29% |

*(Note: `CNNLSTMAttention` achieves the #1 Validation RMSE of `179.14` and the #1 lowest Wet/Rainfall Test RMSE of `237.82` bikes/hour.)*

---

## Repository Structure

```text
seoul-bike-demand-forecasting-Deep-Learning/
├── inputs/
│   └── SeoulBikeData.csv          # Raw UCI Seoul Bike Sharing dataset (8,760 x 14, cp1252)
├── src/                           # Modular Python & PyTorch source package (SEED = 42)
│   ├── config.py                  # Centralized paths, constants, and Okabe-Ito palette
│   ├── utils.py                   # Deterministic seeding, 300-DPI figure saver, CSV/JSON exporters
│   ├── eda.py                     # Stage 2: Descriptive stats, quality audit, VIF, fig01-fig06
│   ├── preprocessing.py           # Stage 3: Magnus 0%-RH repair, Fourier harmonics, splits, fig07
│   ├── models.py                  # Stage 4: DeepMLP, TabularResNet, StackedLSTM, CNNLSTMAttention
│   ├── train.py                   # Stage 4: Hybrid Huber training engine, ablations, fig08
│   ├── evaluate.py                # Stage 5: 1,000-bootstrap CIs, slices, SHAP & Attn XAI, fig09-fig13
│   └── verify_deliverables.py     # Stage 6 deployment architecture & scenario validation figure (fig14)
├── models/                        # Serialized PyTorch .pt checkpoints, preprocessor.joblib, registry
├── outputs/
│   ├── figures/                   # 14 publication-grade 300-DPI PNG figures (fig01..fig14)
│   └── metrics/                   # All statistical audits, training curves, CIs, & XAI tables (CSV/JSON)
├── app/                           # Stage 6 Flask web application & REST inference endpoints
│   ├── app.py                     # Flask factory, UI routes, /api/health, /api/predict, /api/predict_batch
│   ├── inference.py               # Dual-engine inference service, validation, & conformal intervals
│   ├── templates/index.html       # Dispatcher web dashboard
│   └── static/style.css           # Responsive dashboard styling
├── tests/
│   └── test_project.py            # Automated pytest verification suite (7 end-to-end checks)
├── PROJECT_RULES.md               # Reproducibility, data hygiene, and figure/metric standards
├── requirements.txt               # Python & PyTorch package dependencies
└── run_pipeline.py                # Single-command deterministic CRISP-DM pipeline runner
```

---

## Setup & Reproduction

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Full Deterministic CRISP-DM Pipeline (`SEED = 42`)

Regenerates all data audits, train/val/test splits, model checkpoints, `300-DPI` figures (`outputs/figures/`), and `CSV/JSON` metrics (`outputs/metrics/`):

```bash
python run_pipeline.py
```

### 3. Run Automated Verification Suite

Verifies dataset integrity, Magnus sensor repair, strict train-only scaler fitting (zero data leakage), `SEED = 42` PyTorch determinism, `300-DPI` figure metadata, and live Flask REST endpoints:

```bash
pytest tests/test_project.py -v
```

### 4. Launch Stage 6 Flask Web Application

```bash
python -m app.app
```

Open `http://127.0.0.1:5000` in your browser to test interactive single-hour weather presets, `0%` humidity sensor auto-repair, and 72-hour CSV batch sequence forecasting.
