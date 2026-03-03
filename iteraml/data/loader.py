"""Dataset loading and type inference."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iteraml.config import HIGH_CARDINALITY_THRESHOLD
from iteraml.utils.hashing import compute_hash
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class DatasetLoader:
    """Load and prepare datasets for ML pipeline."""

    def __init__(self, data_path: Path | str, target_column: str, seed: int = 42):
        """
        Initialize the dataset loader.

        Args:
            data_path: Path to CSV or Parquet file.
            target_column: Name of the target column.
            seed: Random seed for reproducibility.
        """
        self.data_path = Path(data_path)
        self.target_column = target_column
        self.seed = seed

        self._df: pd.DataFrame | None = None
        self._X: pd.DataFrame | None = None
        self._y: pd.Series | None = None
        self._column_types: dict[str, str] | None = None
        self._dataset_hash: str | None = None

    def load(self) -> "DatasetLoader":
        """
        Load the dataset from file.

        Returns:
            Self for method chaining.

        Raises:
            FileNotFoundError: If data file doesn't exist.
            ValueError: If target column not found.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        logger.info(f"Loading dataset from {self.data_path}")

        # Load based on file extension
        suffix = self.data_path.suffix.lower()
        if suffix == ".csv":
            self._df = pd.read_csv(self.data_path)
        elif suffix in (".parquet", ".pq"):
            self._df = pd.read_parquet(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        # Validate target column exists
        if self.target_column not in self._df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found. "
                f"Available columns: {list(self._df.columns)}"
            )

        # Separate features and target
        self._y = self._df[self.target_column].copy()
        self._X = self._df.drop(columns=[self.target_column]).copy()

        # Infer column types
        self._column_types = self._infer_column_types(self._X)

        # Compute dataset hash
        self._dataset_hash = compute_hash(
            self._df, target_column=self.target_column, seed=self.seed
        )

        logger.info(
            f"Loaded dataset: {len(self._df)} rows, {len(self._X.columns)} features"
        )
        logger.info(f"Dataset hash: {self._dataset_hash[:12]}...")

        return self

    def _infer_column_types(self, df: pd.DataFrame) -> dict[str, str]:
        """
        Infer semantic types for each column.

        Args:
            df: DataFrame to analyze.

        Returns:
            Dict mapping column names to inferred types.
        """
        types = {}

        for col in df.columns:
            types[col] = self._infer_single_column_type(df[col], col)

        return types

    def _infer_single_column_type(self, series: pd.Series, col_name: str) -> str:
        """
        Infer the semantic type of a single column.

        Args:
            series: Column data.
            col_name: Column name (used for heuristics).

        Returns:
            Inferred type string.
        """
        # Check for boolean first
        unique_vals = series.dropna().unique()
        if len(unique_vals) <= 2:
            if set(unique_vals).issubset({0, 1, True, False, "0", "1", "true", "false"}):
                return "bool"

        # Check pandas dtype
        dtype = series.dtype

        # Datetime
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "datetime"

        # Try to parse as datetime
        if dtype == object:
            sample = series.dropna().head(100)
            try:
                pd.to_datetime(sample, infer_datetime_format=True)
                return "datetime"
            except (ValueError, TypeError):
                pass

        # Numeric types
        if pd.api.types.is_numeric_dtype(dtype):
            # Check if it looks like an ID column
            if self._looks_like_id(series, col_name):
                return "id_like"
            return "numeric"

        # Object/string types
        if dtype == object or pd.api.types.is_string_dtype(dtype):
            # Check for ID-like columns
            if self._looks_like_id(series, col_name):
                return "id_like"

            # Check for text (long strings)
            avg_length = series.dropna().astype(str).str.len().mean()
            if avg_length > 50:
                return "text"

            # Otherwise categorical
            return "categorical"

        return "categorical"

    def _looks_like_id(self, series: pd.Series, col_name: str) -> bool:
        """
        Check if a column looks like an identifier.

        Args:
            series: Column data.
            col_name: Column name.

        Returns:
            True if column appears to be an ID.
        """
        name_lower = col_name.lower()

        # Name-based heuristics
        id_patterns = ["id", "idx", "index", "key", "uuid", "guid"]
        if any(pattern in name_lower for pattern in id_patterns):
            return True

        # Check uniqueness ratio (IDs tend to be unique or near-unique)
        n_unique = series.nunique()
        n_total = len(series.dropna())
        if n_total > 0 and n_unique / n_total > 0.9:
            # High uniqueness - likely an ID
            if pd.api.types.is_integer_dtype(series.dtype):
                return True
            if series.dtype == object:
                # Check if values look like IDs (alphanumeric, uniform length, etc.)
                sample = series.dropna().head(100).astype(str)
                if sample.str.match(r"^[A-Za-z0-9_-]+$").all():
                    return True

        return False

    @property
    def df(self) -> pd.DataFrame:
        """Get the full DataFrame."""
        if self._df is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._df

    @property
    def X(self) -> pd.DataFrame:
        """Get feature DataFrame."""
        if self._X is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._X

    @property
    def y(self) -> pd.Series:
        """Get target Series."""
        if self._y is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._y

    @property
    def column_types(self) -> dict[str, str]:
        """Get inferred column types."""
        if self._column_types is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._column_types

    @property
    def dataset_hash(self) -> str:
        """Get dataset hash."""
        if self._dataset_hash is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._dataset_hash

    def get_numeric_columns(self) -> list[str]:
        """Get list of numeric column names."""
        return [col for col, t in self.column_types.items() if t == "numeric"]

    def get_categorical_columns(self) -> list[str]:
        """Get list of categorical column names."""
        return [col for col, t in self.column_types.items() if t == "categorical"]

    def get_boolean_columns(self) -> list[str]:
        """Get list of boolean column names."""
        return [col for col, t in self.column_types.items() if t == "bool"]

    def get_datetime_columns(self) -> list[str]:
        """Get list of datetime column names."""
        return [col for col, t in self.column_types.items() if t == "datetime"]

    def get_text_columns(self) -> list[str]:
        """Get list of text column names."""
        return [col for col, t in self.column_types.items() if t == "text"]

    def get_id_columns(self) -> list[str]:
        """Get list of ID-like column names."""
        return [col for col, t in self.column_types.items() if t == "id_like"]

    def get_high_cardinality_columns(
        self, threshold: int = HIGH_CARDINALITY_THRESHOLD
    ) -> list[str]:
        """Get categorical columns with high cardinality."""
        high_card = []
        for col in self.get_categorical_columns():
            if self._X[col].nunique() > threshold:
                high_card.append(col)
        return high_card

    def get_metadata(self) -> dict[str, Any]:
        """
        Get dataset metadata for profiling.

        Returns:
            Dict with dataset information.
        """
        return {
            "data_path": str(self.data_path),
            "target_column": self.target_column,
            "seed": self.seed,
            "dataset_hash": self.dataset_hash,
            "n_rows": len(self.df),
            "n_features": len(self.X.columns),
            "column_types": self.column_types,
            "numeric_columns": self.get_numeric_columns(),
            "categorical_columns": self.get_categorical_columns(),
            "boolean_columns": self.get_boolean_columns(),
            "datetime_columns": self.get_datetime_columns(),
            "text_columns": self.get_text_columns(),
            "id_columns": self.get_id_columns(),
        }
