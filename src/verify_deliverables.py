"""Stage 6 Deployment Figure Generator (fig14) & Deliverable Word-Count Verifier."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from app.app import PRESET_SCENARIOS, create_app
from src.config import DOCS_DIR, FIGURES_DIR, FIGURE_DPI, METRICS_DIR, OVERLEAF_DIR, PALETTE
from src.utils import configure_academic_plot_style, save_figure, save_metrics_json


def generate_deployment_figure() -> Path:
    """Query Flask test_client across all 5 operational presets and render fig14 (300 DPI)."""
    configure_academic_plot_style()
    app = create_app()
    app.config["TESTING"] = True

    scenario_names = []
    resnet_preds = []
    low_90s = []
    high_90s = []
    latencies = []
    tiers = []

    with app.test_client() as client:
        for preset in PRESET_SCENARIOS:
            resp = client.post("/api/predict", json=preset["payload"])
            data = json.loads(resp.data)
            scenario_names.append(preset["label"].replace(" (Functioning=No)", ""))
            resnet_preds.append(data["predicted_bikes"])
            low_90s.append(data["interval_90"][0])
            high_90s.append(data["interval_90"][1])
            latencies.append(data["latency_ms"])
            tiers.append(data["rebalancing"]["tier_code"].replace("TIER_", "T"))

    fig, axes = plt.subplots(
        1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )

    # Panel (a): Flask Production Deployment Architecture Diagram
    ax_arch = axes[0]
    ax_arch.set_xlim(0, 10)
    ax_arch.set_ylim(0, 10)
    ax_arch.axis("off")
    ax_arch.set_title("(a) Stage 6 Flask Microservice & Model Registry Architecture")

    boxes = [
        (0.5, 7.6, 4.0, 1.6, "Dispatcher Web UI\n(HTML5 + Preset & CSV Console)", "#DBEAFE", PALETTE["navy"]),
        (5.4, 7.6, 4.1, 1.6, "External Transit Systems\n(JSON POST /api/predict & /batch)", "#E0F2FE", PALETTE["blue"]),
        (1.6, 4.8, 6.8, 1.7, "Flask Inference Gateway (app/app.py + inference.py)\nSchema Bounds Check • Magnus 0%-RH Repair • Functioning Gate", "#FEF3C7", "#92400E"),
        (0.5, 1.5, 4.2, 2.1, "Point-in-Time Engine\nTabularResNet.pt + Preprocessor\n+ 90% Conformal Interval", "#DCFCE7", "#166534"),
        (5.3, 1.5, 4.2, 2.1, "24h Sequence Engine\nCNNLSTMAttention.pt\n(Conv1d + BiLSTM + Attn)", "#F3E8FF", "#6B21A8"),
    ]
    for x, y, w, h, text, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax_arch.add_patch(rect)
        ax_arch.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="semibold",
            color="#1A202C",
        )

    arrows = [
        ((2.5, 7.5), (3.8, 6.6)),
        ((7.4, 7.5), (6.2, 6.6)),
        ((3.8, 4.7), (2.6, 3.7)),
        ((6.2, 4.7), (7.4, 3.7)),
    ]
    for start, end in arrows:
        ax_arch.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "<->", "lw": 1.6, "color": "#334155"},
        )
    ax_arch.text(
        5.0,
        0.55,
        "Artifacts: models/*.pt + preprocessor.joblib + model_registry.json (SEED=42)",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#475569",
    )

    # Panel (b): Live Flask Endpoint Scenario Verification
    ax_sc = axes[1]
    y_pos = np.arange(len(scenario_names))[::-1]
    preds_arr = np.array(resnet_preds, dtype=float)
    err_low = np.maximum(0.0, preds_arr - np.array(low_90s, dtype=float))
    err_high = np.maximum(0.0, np.array(high_90s, dtype=float) - preds_arr)

    bar_colors = [
        PALETTE["grey"] if p == 0 else (PALETTE["red"] if p >= 1600 else (PALETTE["orange"] if p >= 900 else PALETTE["blue"]))
        for p in preds_arr
    ]
    ax_sc.barh(
        y_pos,
        preds_arr,
        xerr=[err_low, err_high],
        color=bar_colors,
        alpha=0.88,
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
    )
    ax_sc.set_yticks(y_pos)
    ax_sc.set_yticklabels(scenario_names)
    for yp, pred_v, hi_v, tier_lbl, lat_v in zip(y_pos, preds_arr, high_90s, tiers, latencies):
        ax_sc.text(
            hi_v + 45,
            yp,
            f"{int(pred_v)} bikes/h ({tier_lbl}, {lat_v:.1f} ms)",
            va="center",
            fontsize=8.3,
            fontweight="semibold",
        )
    ax_sc.set_xlim(0, max(high_90s) * 1.36)
    ax_sc.set_title("(b) Verified Flask /api/predict Outputs Across Operational Scenarios")
    ax_sc.set_xlabel("Predicted Demand + 90% Conformal Prediction Interval (bikes/hour)")

    fig.suptitle(
        "Stage 6 Production Deployment: Flask REST/UI Architecture and Live Scenario Validation",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, "fig14_flask_deployment_architecture_and_ui.png")


def count_latex_body_words(tex_path: Path) -> Dict[str, int]:
    """Count prose words in Overleaf main.tex (excluding LaTeX macros, preamble, and appendix slides)."""
    raw = tex_path.read_text(encoding="utf-8")
    if "\\begin{document}" in raw:
        raw = raw.split("\\begin{document}", 1)[1]
    if "\\end{document}" in raw:
        raw = raw.split("\\end{document}", 1)[0]

    # Split main report prose vs post-conclusion presentation material
    if "\\appendix" in raw:
        main_part, appendix_part = raw.split("\\appendix", 1)
    else:
        main_part, appendix_part = raw, ""

    def _clean_count(text: str) -> int:
        # Remove comments
        text = re.sub(r"%.*", " ", text)
        # Remove tabular/figure/equation environments that aren't prose paragraphs, keep captions?
        # Keep text inside \section{}, \subsection{}, \textbf{}, \emph{}, etc., strip command names
        text = re.sub(r"\\begin\{(tabular|equation|align|thebibliography|lstlisting)\*?\}.*?\\end\{\1\*?\}", " ", text, flags=re.S)
        text = re.sub(r"\\(cite|citep|citet|ref|eqref|label|includegraphics|bibliographystyle|bibliography|toprule|midrule|bottomrule|cmidrule)(\[[^\]]*\])?\{[^}]*\}", " ", text)
        text = re.sub(r"\\[a-zA-Z@]+(\[[^\]]*\])?", " ", text)
        text = re.sub(r"[{}$&~^_]", " ", text)
        words = re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)
        return len(words)

    return {
        "main_report_prose_words": _clean_count(main_part),
        "appendix_presentation_words": _clean_count(appendix_part),
        "combined_document_words": _clean_count(main_part) + _clean_count(appendix_part),
    }


def main() -> None:
    fig14_path = generate_deployment_figure()
    print(f"Saved deployment figure: {fig14_path} ({FIGURE_DPI} DPI)")

    tex_file = OVERLEAF_DIR / "main.tex"
    if tex_file.exists():
        wc = count_latex_body_words(tex_file)
        save_metrics_json(wc, "report_word_count_audit")
        print("Overleaf Report Word Count Audit:", wc)


if __name__ == "__main__":
    main()
