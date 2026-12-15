from __future__ import annotations

from pathlib import Path

import pandas as pd


CANONICAL_COLUMNS = {
    "PEGDE-doping content": "pegde",
    "Jsc (mA/cm^2)": "jsc",
    "Voc (V)": "voc",
    "FF (%)": "ff",
    "Pmax (mW)": "pmax",
    "Vmax(V)": "vmax",
    "Imax(mA)": "imax",
    "PCE(%)": "pce",
}

DISPLAY_NAMES = {
    "pegde": "PEGDE concentration",
    "jsc": "Jsc (mA/cm^2)",
    "voc": "Voc (V)",
    "ff": "FF (%)",
    "pmax": "Pmax (mW)",
    "vmax": "Vmax (V)",
    "imax": "Imax (mA)",
    "pce": "PCE (%)",
}

RESPONSE_COLUMNS = ["pce", "jsc", "voc", "ff", "pmax"]


def find_input_file(root: Path, explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = root / path
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path

    matches = sorted(root.glob("*.xlsx"))
    if not matches:
        raise FileNotFoundError("No .xlsx file found in project root.")
    if len(matches) > 1:
        named = [p for p in matches if "PEGDE" in p.name.upper()]
        if named:
            return named[0]
    return matches[0]


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={c: CANONICAL_COLUMNS.get(str(c).strip(), str(c).strip()) for c in df.columns})

    required = ["pegde", "pce", "jsc", "voc", "ff", "pmax"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")

    keep = [c for c in ["pegde", "jsc", "voc", "ff", "pmax", "vmax", "imax", "pce"] if c in df.columns]
    df = df[keep].copy()
    for col in keep:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["pegde", "pce"]).sort_values("pegde").reset_index(drop=True)
    if df["pegde"].duplicated().any():
        df = df.groupby("pegde", as_index=False).mean(numeric_only=True)
    return df
