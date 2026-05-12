"""Feature preprocessing pipeline for IDS datasets."""

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger(__name__)

_DROP_SUBSTRINGS = ["mac", "ip", "src_ip", "dst_ip", "timestamp", "frame.time", "flow id"]


def _should_drop(col: str) -> bool:
    """Return True if the column name matches a known identifier substring."""
    col_lower = col.lower()
    return any(sub in col_lower for sub in _DROP_SUBSTRINGS)


def preprocess(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess a raw IDS DataFrame into float32 X and int32 y arrays.

    Steps: drop identifiers, fill NaN/inf, one-hot encode, min-max scale,
    extract label.
    """
    df = df.copy()

    # Step 1: drop identifier columns
    cols_to_drop = set()
    for col in df.columns:
        if col == "label":
            continue
        if _should_drop(col):
            cols_to_drop.add(col)
            continue
        if df[col].dtype == object and df[col].nunique() > 50:
            cols_to_drop.add(col)

    if cols_to_drop:
        logger.info("Dropping identifier/high-cardinality columns: %s", cols_to_drop)
        df = df.drop(columns=list(cols_to_drop))

    # Extract label before further processing
    if "label" not in df.columns:
        raise KeyError("'label' column missing after preprocessing step 1.")
    y_raw = df["label"].copy()
    df = df.drop(columns=["label"])

    # Step 2: fill NaN and inf with 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    cat_cols = df.select_dtypes(include=["object"]).columns
    df[cat_cols] = df[cat_cols].fillna("missing")

    # Step 3: one-hot encode remaining categoricals
    if len(cat_cols) > 0:
        logger.info("One-hot encoding %d categorical columns", len(cat_cols))
        df = pd.get_dummies(df, columns=list(cat_cols), drop_first=False)

    # Step 4: min-max scale numeric columns to [0, 1]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        scaler = MinMaxScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    X = df.values.astype(np.float32)

    # Step 5: encode labels to integer class indices
    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str)).astype(np.int32)

    logger.info("Preprocessed: X shape=%s, %d classes", X.shape, len(le.classes_))
    return X, y
