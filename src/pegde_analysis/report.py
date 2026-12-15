from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_report(
    path: Path,
    input_file: Path,
    summary: pd.DataFrame,
    best_row: pd.Series,
    practical_window: tuple[float, float],
    ml_metrics: pd.DataFrame | None = None,
    selected_model: str | None = None,
    split_counts: dict[str, int] | None = None,
) -> None:
    observed_best = summary.loc[summary["pce"].idxmax()]

    text = f"""# PEGDE Concentration Optimization Report

## Data

- Source file: `{input_file.name}`
- Number of measured concentration points: {len(summary)}
- Concentration range: {summary["pegde"].min():.4g} to {summary["pegde"].max():.4g}
- Missing values after cleaning: {int(summary.isna().sum().sum())}

## Main Result

- Best observed concentration: **{observed_best["pegde"]:.4g}**
- Best observed PCE: **{observed_best["pce"]:.4f}%**
- Piecewise-linear predicted optimum concentration: **{best_row["pegde"]:.4g}**
- Piecewise-linear predicted optimum PCE: **{best_row["pce_linear"]:.4f}%**
- Practical high-performance window, defined as PCE >= 99% of predicted maximum: **{practical_window[0]:.4g} to {practical_window[1]:.4g}**
"""

    if ml_metrics is not None and selected_model is not None:
        selected_rows = ml_metrics.loc[ml_metrics["model"] == selected_model].copy()
        if "target" in selected_rows.columns:
            selected_rows = selected_rows.loc[selected_rows["target"] == "all_targets"].copy()
        test_row = selected_rows.loc[selected_rows["split"] == "test"].iloc[0]
        counts_text = ""
        if split_counts:
            counts_text = (
                f"- Random split counts: train={split_counts.get('train', 0)}, "
                f"validation={split_counts.get('validation', 0)}, test={split_counts.get('test', 0)}\n"
            )

        text += f"""
## PEGDE Prediction Model

- Input features: Jsc, Voc, FF, Pmax, Vmax, Imax, and PCE
- Label: PEGDE concentration
- Neural network logic: train-only standardization, Multi-Head Attention, residual LayerNorm blocks, Dropout, GradientTape-based adversarial input perturbation, and validation-driven hyperparameter selection
- Modeling table: piecewise-linear interpolated data
{counts_text}- Model: **{selected_model}**
- Test MAE for PEGDE concentration: **{test_row["mae"]:.2f}**
- Test RMSE for PEGDE concentration: **{test_row["rmse"]:.2f}**
- Test R2 for PEGDE concentration: **{test_row["r2"]:.2f}**

| Split | RMSE | MAE | R2 | n |
|---|---:|---:|---:|---:|
"""
        split_order = {"train": 0, "validation": 1, "test": 2}
        selected_rows = selected_rows.sort_values("split", key=lambda s: s.map(split_order))
        for row in selected_rows.itertuples(index=False):
            text += f"| {row.split} | {row.rmse:.2f} | {row.mae:.2f} | {row.r2:.2f} | {int(row.n)} |\n"

    text += f"""
## Interpretation

The current data show a clear non-linear dose-response pattern. Low PEGDE concentration improves the device performance, while high concentration causes performance degradation. The peak is close to the measured 0.50 concentration point, and the optimized interpolation result should be interpreted as a local concentration recommendation inside the measured range.

The normalized interpolated response curve compares Jsc, Voc, FF, and PCE after independent 0-1 normalization and is used to visualize the concentration-dependent response trend.

The response model is fixed to **Attention adversarial neural network**. It predicts PEGDE concentration from interpolated photovoltaic performance labels using feature-token Multi-Head Attention, LayerNorm, Dropout, and clean-plus-adversarial training.

The random train/validation/test split is performed on the interpolated table with a fixed random seed, so its metrics describe how well the model reproduces the interpolated response surface. They should not be treated as independent experimental generalization metrics. Because the dataset contains only {len(summary)} measured points and no repeated measurements, the most defensible conclusion is a trend-based optimization rather than a formal statistical proof.

## Recommended Next Experiments

1. Add replicate devices at 0.40, 0.45, 0.50, 0.55, and 0.60.
2. Report mean and standard deviation for PCE, Jsc, Voc, FF, and Pmax.
3. Refit the same project after adding repeats; the analysis will automatically average duplicated concentrations.
4. Treat concentrations above 1.0 as degradation-region controls rather than primary optimization candidates.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
