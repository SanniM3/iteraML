"""Deterministic hashing utilities for reproducibility tracking."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def compute_hash(
    data: pd.DataFrame | Path | str | dict[str, Any],
    target_column: str | None = None,
    seed: int | None = None,
) -> str:
    """
    Compute a deterministic SHA-256 hash for tracking dataset/config identity.

    Args:
        data: DataFrame, file path, or configuration dict to hash.
        target_column: Target column name (included in hash if provided).
        seed: Random seed (included in hash if provided).

    Returns:
        Hex string of the SHA-256 hash.
    """
    hasher = hashlib.sha256()

    if isinstance(data, pd.DataFrame):
        # Hash DataFrame content deterministically
        # Use to_json for consistent serialization
        content = data.to_json(orient="split", date_format="iso")
        hasher.update(content.encode("utf-8"))
    elif isinstance(data, (Path, str)):
        # Hash file content
        path = Path(data)
        if path.exists():
            hasher.update(path.read_bytes())
        else:
            hasher.update(str(path).encode("utf-8"))
    elif isinstance(data, dict):
        # Hash dict as sorted JSON
        content = json.dumps(data, sort_keys=True, default=str)
        hasher.update(content.encode("utf-8"))
    else:
        raise TypeError(f"Unsupported data type for hashing: {type(data)}")

    # Include target column in hash
    if target_column is not None:
        hasher.update(f"target:{target_column}".encode("utf-8"))

    # Include seed in hash
    if seed is not None:
        hasher.update(f"seed:{seed}".encode("utf-8"))

    return hasher.hexdigest()


def compute_recipe_hash(recipe_dict: dict[str, Any]) -> str:
    """
    Compute a hash for a recipe configuration.

    Args:
        recipe_dict: Recipe as a dictionary.

    Returns:
        Short (12 char) hex hash for recipe identification.
    """
    content = json.dumps(recipe_dict, sort_keys=True, default=str)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
