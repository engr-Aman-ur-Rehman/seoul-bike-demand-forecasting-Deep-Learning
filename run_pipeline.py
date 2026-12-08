r"""Master End-to-End CRISP-DM Execution Pipeline (Stages 2 -> 5).

Usage:
    .\.venv\Scripts\python.exe run_pipeline.py
"""

from __future__ import annotations

import time

from src.config import GLOBAL_SEED
from src.eda import run_eda
from src.evaluate import run_evaluation
from src.preprocessing import prepare_datasets
from src.train import run_training
from src.utils import set_all_seeds


def main() -> None:
    t_start = time.perf_counter()
    set_all_seeds(GLOBAL_SEED)

    print("=" * 72)
    print("[Stage 2/6] Running Data Understanding & Quality Verification (EDA)...")
    run_eda()
    print("  -> Exported summary tables & fig01..fig06 (300 DPI).")

    print("=" * 72)
    print("[Stage 3/6] Running Physics Cleaning, Feature Engineering & Splits...")
    bundle = prepare_datasets(save_artifacts=True)
    print(
        f"  -> Features={len(bundle.feature_names)} | "
        f"Train={len(bundle.split_indices['train'])}, "
        f"Val={len(bundle.split_indices['val'])}, "
        f"Test={len(bundle.split_indices['test'])} | Saved fig07."
    )

    print("=" * 72)
    print("[Stage 4/6] Training Classical Baselines & 4 PyTorch DL Architectures...")
    train_artifacts = run_training(bundle=bundle)
    for m_name, meta in train_artifacts["dl_meta"].items():
        print(
            f"  -> {m_name:18s} | Params={meta['parameters']:7,d} | "
            f"BestEpoch={meta['best_epoch']:3d} | "
            f"ValRMSE={meta['best_val_rmse']:6.2f} | TestRMSE={meta['test_rmse']:6.2f}"
        )

    print("=" * 72)
    print("[Stage 5/6] Running Bootstrap Evaluation, Slice Audits, & SHAP/Attn XAI...")
    eval_out = run_evaluation(train_artifacts)
    print("\nHeld-Out Test Comparison Summary:")
    print(
        eval_out["comp_df"][
            [
                "model",
                "test_rmse",
                "rmse_ci_low",
                "rmse_ci_high",
                "test_mae",
                "test_r2",
                "conformal_test_coverage_pct",
            ]
        ].to_string(index=False)
    )
    elapsed = time.perf_counter() - t_start
    print("=" * 72)
    print(f"Pipeline completed deterministically (SEED={GLOBAL_SEED}) in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
