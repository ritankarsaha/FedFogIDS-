"""Dataset loader for BoT-IoT, ToN-IoT, and CIC-IDS-2018."""

import logging
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_DATASET_CONFIGS = {
    "bot_iot": {
        "label_col": "label",
        "sample_n": 1_000_000,
        "instructions": (
            "Download BoT-IoT from https://www.kaggle.com/datasets/azaharulhaq/botiot\n"
            "and place CSV files in the data directory."
        ),
    },
    "ton_iot": {
        "label_col": "label",
        "sample_n": 50_000,
        "instructions": (
            "Download ToN-IoT from https://www.kaggle.com/datasets/azaharulhaq/toniot\n"
            "and place CSV files in the data directory."
        ),
    },
    "cicids_2018": {
        "label_col": " Label",
        "sample_n": 500_000,
        "instructions": (
            "Download CIC-IDS-2018 from https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv\n"
            "and place CSV files in the data directory."
        ),
    },
}


def _find_csvs(data_dir: str, dataset_name: str) -> list[Path]:
    """Find CSV files for the given dataset name in data_dir."""
    base = Path(data_dir)
    candidates = []
    # Look in a subdirectory named after the dataset first
    sub = base / dataset_name
    if sub.exists():
        candidates = sorted(sub.glob("*.csv"))
    if not candidates:
        candidates = sorted(base.glob(f"{dataset_name}*.csv"))
    if not candidates:
        candidates = sorted(base.glob("*.csv"))
    return candidates


def load_dataset(name: str, data_dir: str) -> pd.DataFrame:
    """Load and sample a dataset by name from data_dir.

    Supported names: 'bot_iot', 'ton_iot', 'cicids_2018'.
    Returns a DataFrame with the label column normalised to 'label'.
    """
    if name not in _DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(_DATASET_CONFIGS)}")

    cfg = _DATASET_CONFIGS[name]
    csv_files = _find_csvs(data_dir, name)

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found for dataset '{name}' in '{data_dir}'.\n"
            f"Download instructions:\n{cfg['instructions']}\n"
            f"Place files in: {os.path.abspath(data_dir)}"
        )

    logger.info("Loading %s from %d file(s) in %s", name, len(csv_files), data_dir)

    chunks = []
    for f in csv_files:
        try:
            chunk = pd.read_csv(f, low_memory=False)
            # Strip all column names to remove leading/trailing whitespace
            chunk.columns = chunk.columns.str.strip()
            chunks.append(chunk)
            logger.info("  Loaded %s (%d rows)", f.name, len(chunk))
        except Exception as exc:
            logger.warning("  Skipping %s: %s", f.name, exc)

    if not chunks:
        raise RuntimeError(f"All CSV files for '{name}' failed to load.")

    df = pd.concat(chunks, ignore_index=True)

    # Normalise label column name (after stripping whitespace above)
    raw_label = cfg["label_col"].strip()
    if raw_label not in df.columns:
        raise KeyError(
            f"Label column '{raw_label}' not found in {name}. "
            f"Available columns: {list(df.columns[:10])}..."
        )

    if raw_label != "label":
        df = df.rename(columns={raw_label: "label"})

    # Stratified sampling
    sample_n = cfg["sample_n"]
    if len(df) > sample_n:
        logger.info("Sampling %d rows from %d (stratified on label)", sample_n, len(df))
        df = (
            df.groupby("label", group_keys=False)
            .apply(
                lambda g: g.sample(
                    n=max(1, int(sample_n * len(g) / len(df))),
                    random_state=42,
                )
            )
            .reset_index(drop=True)
        )
        # Top up if slightly under due to rounding
        if len(df) < sample_n:
            extra = df.sample(n=sample_n - len(df), random_state=42)
            df = pd.concat([df, extra], ignore_index=True)
        elif len(df) > sample_n:
            df = df.iloc[:sample_n]

    logger.info("Dataset '%s' loaded: %d rows, %d columns", name, len(df), len(df.columns))
    return df
