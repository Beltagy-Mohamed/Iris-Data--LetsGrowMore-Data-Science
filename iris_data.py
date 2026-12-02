"""Validated ingestion of the headerless, five-column Iris teaching dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


IRIS_COLUMNS = ["Sepal_Length", "Sepal_Width", "Petal_Length", "Petal_Width", "Species"]
SPECIES = {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
EXPECTED_ROWS = 150


def _measurements(frame: pd.DataFrame) -> pd.DataFrame:
    try:
        features = frame[IRIS_COLUMNS[:-1]].apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("Iris measurements must be numeric; remove any header row") from error
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Iris measurements must be finite and nonmissing")
    if features.le(0).any().any():
        raise ValueError("Iris measurements must be positive")
    return features


def load_iris(path: str | Path, expected_rows: int | None = EXPECTED_ROWS) -> pd.DataFrame:
    """Read every observation, validate schema/values, and optionally require 150 rows.

    Input is headerless CSV in feature/target order given by IRIS_COLUMNS; missing,
    nonpositive or nonfinite measurements and unknown species raise ValueError.
    File access errors propagate with the requested path. Tests may disable the
    canonical row-count check explicitly with expected_rows=None.
    """
    try:
        frame = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError as error:
        raise ValueError("Iris input is empty") from error
    if frame.shape[1] != len(IRIS_COLUMNS):
        raise ValueError("Iris input must have exactly five columns and no header")
    frame.columns = IRIS_COLUMNS
    frame[IRIS_COLUMNS[:-1]] = _measurements(frame)
    frame["Species"] = frame["Species"].astype("string").str.strip()
    if not frame["Species"].isin(SPECIES).all():
        raise ValueError("Iris species must be Iris-setosa, Iris-versicolor or Iris-virginica")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} Iris observations; found {len(frame)}")
    return frame
