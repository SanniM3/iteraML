"""Tests for data loading functionality."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from iteraml.data.loader import DatasetLoader


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({
        "numeric_col": [1.0, 2.0, 3.0, 4.0, 5.0],
        "categorical_col": ["a", "b", "a", "b", "c"],
        "id_col": ["id_001", "id_002", "id_003", "id_004", "id_005"],
        "bool_col": [True, False, True, False, True],
        "target": [0, 1, 0, 1, 1],
    })


@pytest.fixture
def sample_csv(sample_df):
    """Create a temporary CSV file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        sample_df.to_csv(f, index=False)
        return Path(f.name)


class TestDatasetLoader:
    """Test suite for DatasetLoader."""

    def test_load_csv(self, sample_csv):
        """Test loading a CSV file."""
        loader = DatasetLoader(sample_csv, "target")
        loader.load()

        assert len(loader.df) == 5
        assert len(loader.X.columns) == 4
        assert len(loader.y) == 5

    def test_target_extraction(self, sample_csv):
        """Test that target column is correctly extracted."""
        loader = DatasetLoader(sample_csv, "target").load()

        assert "target" not in loader.X.columns
        assert list(loader.y) == [0, 1, 0, 1, 1]

    def test_column_type_inference(self, sample_csv):
        """Test automatic column type inference."""
        loader = DatasetLoader(sample_csv, "target").load()
        types = loader.column_types

        assert types["numeric_col"] == "numeric"
        assert types["categorical_col"] == "categorical"
        assert types["id_col"] == "id_like"
        assert types["bool_col"] == "bool"

    def test_get_columns_by_type(self, sample_csv):
        """Test getting columns by type."""
        loader = DatasetLoader(sample_csv, "target").load()

        assert loader.get_numeric_columns() == ["numeric_col"]
        assert loader.get_categorical_columns() == ["categorical_col"]
        assert loader.get_id_columns() == ["id_col"]
        assert loader.get_boolean_columns() == ["bool_col"]

    def test_dataset_hash_determinism(self, sample_csv):
        """Test that dataset hash is deterministic."""
        loader1 = DatasetLoader(sample_csv, "target", seed=42).load()
        loader2 = DatasetLoader(sample_csv, "target", seed=42).load()

        assert loader1.dataset_hash == loader2.dataset_hash

    def test_dataset_hash_changes_with_seed(self, sample_csv):
        """Test that hash changes with different seed."""
        loader1 = DatasetLoader(sample_csv, "target", seed=42).load()
        loader2 = DatasetLoader(sample_csv, "target", seed=123).load()

        assert loader1.dataset_hash != loader2.dataset_hash

    def test_missing_target_column_raises(self, sample_csv):
        """Test that missing target column raises error."""
        loader = DatasetLoader(sample_csv, "nonexistent")

        with pytest.raises(ValueError, match="Target column"):
            loader.load()

    def test_missing_file_raises(self):
        """Test that missing file raises error."""
        loader = DatasetLoader("/nonexistent/path.csv", "target")

        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_get_metadata(self, sample_csv):
        """Test metadata generation."""
        loader = DatasetLoader(sample_csv, "target").load()
        metadata = loader.get_metadata()

        assert metadata["n_rows"] == 5
        assert metadata["n_features"] == 4
        assert "dataset_hash" in metadata
        assert metadata["target_column"] == "target"
