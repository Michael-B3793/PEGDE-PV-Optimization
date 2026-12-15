from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pegde_analysis.data import find_input_file, load_dataset
from pegde_analysis.report import write_report
from pegde_analysis.response_model import (
    ResponseModelConfig,
    build_training_history_table,
    build_response_model_table,
    exact_shapley_values,
    predict_response_model_curve,
    train_response_model,
)
from pegde_analysis.training import SplitConfig, make_random_split


def build_interpolation_grid(x: np.ndarray, step: float) -> np.ndarray:
    """Build a fixed-step grid while preserving all original x values."""
    x = np.asarray(x, dtype=float)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    decimals = 3
    fixed_grid = np.round(np.arange(xmin, xmax + step / 2, step), decimals)
    merged = np.concatenate([fixed_grid, x])
    merged = np.array(sorted({round(float(v), decimals) for v in merged if xmin <= float(v) <= xmax}))
    return merged


def build_dense_predictions(df: pd.DataFrame, step: float = 0.05) -> pd.DataFrame:
    x = df["pegde"].to_numpy(dtype=float)
    dense_x = build_interpolation_grid(x, step)
    dense = pd.DataFrame({"pegde": dense_x})

    interpolated_metrics = [c for c in ["pce", "jsc", "voc", "ff", "pmax", "vmax", "imax"] if c in df.columns]
    for metric in interpolated_metrics:
        y = df[metric].to_numpy(dtype=float)
        dense[f"{metric}_linear"] = np.interp(dense_x, x, y)
        for original_x, original_y in zip(x, y):
            mask = np.isclose(dense["pegde"].to_numpy(dtype=float), original_x, atol=1e-12)
            dense.loc[mask, f"{metric}_linear"] = original_y

    return dense


def make_summary(df: pd.DataFrame, dense: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float], pd.Series]:
    best_idx = dense["pce_linear"].idxmax()
    best_row = dense.loc[best_idx]
    threshold = float(best_row["pce_linear"]) * 0.99
    window_data = dense.loc[dense["pce_linear"] >= threshold, "pegde"]
    practical_window = (float(window_data.min()), float(window_data.max()))

    summary = pd.DataFrame(
        [
            {"item": "observed_best_pegde", "value": float(df.loc[df["pce"].idxmax(), "pegde"])},
            {"item": "observed_best_pce", "value": float(df["pce"].max())},
            {"item": "linear_best_pegde", "value": float(best_row["pegde"])},
            {"item": "linear_best_pce", "value": float(best_row["pce_linear"])},
            {"item": "pce_99pct_window_low", "value": practical_window[0]},
            {"item": "pce_99pct_window_high", "value": practical_window[1]},
        ]
    )
    return summary, practical_window, best_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PEGDE concentration effects on photovoltaic performance.")
    parser.add_argument("--input", default=None, help="Path to the source Excel file.")
    parser.add_argument("--output", default=str(ROOT / "outputs"), help="Output directory.")
    parser.add_argument("--step", type=float, default=0.05, help="Fixed interpolation step, default: 0.05.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for train/validation/test split.")
    parser.add_argument("--train-frac", type=float, default=0.70, help="Training fraction for interpolated data.")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation fraction for interpolated data.")
    args = parser.parse_args()

    input_file = find_input_file(ROOT, args.input)
    output_dir = Path(args.output)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(input_file)
    dense = build_dense_predictions(df, step=args.step)
    test_frac = 1.0 - args.train_frac - args.val_frac
    split_config = SplitConfig(
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=test_frac,
        random_state=args.random_state,
    )
    split_data = make_random_split(
        dense,
        target_col="pce_linear",
        config=split_config,
    )
    response_table = build_response_model_table(dense, split_data)
    response_config = ResponseModelConfig(random_state=args.random_state)
    response_metrics, response_predictions, response_latent, response_model = train_response_model(
        response_table,
        config=response_config,
    )
    selected_model = response_model.model_name
    training_history = build_training_history_table(response_model)
    selected_curve = predict_response_model_curve(dense, response_model)
    shap_values = exact_shapley_values(response_model, response_table)
    opt_summary, practical_window, best_row = make_summary(df, dense)

    df.to_csv(tables_dir / "cleaned_data.csv", index=False, encoding="utf-8-sig")
    dense.to_csv(tables_dir / "dense_predictions.csv", index=False, encoding="utf-8-sig")
    split_data.to_csv(tables_dir / "interpolated_split_data.csv", index=False, encoding="utf-8-sig")
    response_table.to_csv(tables_dir / "standardized_mlp_training_data.csv", index=False, encoding="utf-8-sig")
    response_metrics.to_csv(tables_dir / "standardized_mlp_metrics.csv", index=False, encoding="utf-8-sig")
    response_predictions.to_csv(tables_dir / "standardized_mlp_predictions.csv", index=False, encoding="utf-8-sig")
    response_latent.to_csv(tables_dir / "standardized_mlp_latent_features.csv", index=False, encoding="utf-8-sig")
    training_history.to_csv(tables_dir / "attention_adversarial_training_history.csv", index=False, encoding="utf-8-sig")
    shap_values.to_csv(tables_dir / "standardized_mlp_shap_values.csv", index=False, encoding="utf-8-sig")
    selected_curve.to_csv(tables_dir / "selected_model_curve.csv", index=False, encoding="utf-8-sig")
    opt_summary.to_csv(tables_dir / "optimization_summary.csv", index=False, encoding="utf-8-sig")

    split_counts = split_data["split"].value_counts().to_dict()
    write_report(
        output_dir / "report.md",
        input_file,
        df,
        best_row,
        practical_window,
        ml_metrics=response_metrics,
        selected_model=selected_model,
        split_counts=split_counts,
    )

    print("PEGDE analysis complete.")
    print(f"Input: {input_file}")
    print(f"Best observed PCE: {df['pce'].max():.4f}% at PEGDE={df.loc[df['pce'].idxmax(), 'pegde']:.4g}")
    print(f"Piecewise linear optimum: PCE={best_row['pce_linear']:.4f}% at PEGDE={best_row['pegde']:.4g}")
    print(f"99% PCE window: {practical_window[0]:.4g} to {practical_window[1]:.4g}")
    print(f"PEGDE prediction model: {selected_model}")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
