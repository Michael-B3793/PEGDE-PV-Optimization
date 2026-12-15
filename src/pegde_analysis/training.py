from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    random_state: int = 42


def make_random_split(
    dense: pd.DataFrame,
    target_col: str = "pce_linear",
    config: SplitConfig = SplitConfig(),
) -> pd.DataFrame:
    if abs(config.train_frac + config.val_frac + config.test_frac - 1.0) > 1e-9:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.")
    if target_col not in dense.columns:
        raise ValueError(f"Target column not found in dense predictions: {target_col}")

    rng = np.random.default_rng(config.random_state)
    n = len(dense)
    order = rng.permutation(n)
    n_train = int(round(n * config.train_frac))
    n_val = int(round(n * config.val_frac))
    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))

    split = np.array(["test"] * n, dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train : n_train + n_val]] = "validation"

    result = dense[["pegde", target_col]].copy()
    result = result.rename(columns={target_col: "split_target"})
    result["split"] = split
    result["random_state"] = config.random_state
    return result.sort_values("pegde").reset_index(drop=True)
def make_concentration_block_split(
    dense: pd.DataFrame,
    target_col: str = "pce_linear",
    test_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] = ((0.75, 1.50),),
    val_frac: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Split interpolated data by PEGDE concentration blocks.

    Test set is a completely held-out concentration interval.
    Validation set is randomly sampled from the remaining non-test region.
    Training set is the rest.
    """
    if "pegde" not in dense.columns:
        raise ValueError("Column 'pegde' is required.")
    if target_col not in dense.columns:
        raise ValueError(f"Target column not found in dense predictions: {target_col}")

    result = dense[["pegde", target_col]].copy()
    result = result.rename(columns={target_col: "split_target"})
    result["split"] = "train"
    result["random_state"] = random_state

    pegde = result["pegde"].to_numpy(dtype=float)

    test_mask = np.zeros(len(result), dtype=bool)
    for low, high in test_ranges:
        if low > high:
            raise ValueError(f"Invalid test range: ({low}, {high})")
        test_mask |= (pegde >= low) & (pegde <= high)

    if test_mask.sum() == 0:
        raise ValueError(f"No rows found in test_ranges={test_ranges}")

    result.loc[test_mask, "split"] = "test"

    remaining_idx = result.index[~test_mask].to_numpy()
    if len(remaining_idx) < 2:
        raise ValueError("Not enough non-test samples for train/validation split.")

    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(remaining_idx)

    n_val = int(round(len(shuffled) * val_frac))
    n_val = max(1, min(n_val, len(shuffled) - 1))

    val_idx = shuffled[:n_val]
    result.loc[val_idx, "split"] = "validation"

    return result.sort_values("pegde").reset_index(drop=True)
