"""Tests for data profiling functionality."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from iteraml.data.loader import DatasetLoader
from iteraml.data.profiler import DataProfiler


@pytest.fixture
def imbalanced_df():
    """Create an imbalanced DataFrame."""
    return pd.DataFrame({
        "feature1": range(100),
        "feature2": ["cat"] * 90 + ["dog"] * 10,
        "target": [0] * 90 + [1] * 10,  # 9:1 imbalance
    })


@pytest.fixture
def imbalanced_csv(imbalanced_df):
    """Create a temporary CSV file with imbalanced data."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        imbalanced_df.to_csv(f, index=False)
        return Path(f.name)


@pytest.fixture
def missing_df():
    """Create a DataFrame with missing values."""
    return pd.DataFrame({
        "complete": [1, 2, 3, 4, 5],
        "some_missing": [1, None, 3, None, 5],
        "mostly_missing": [None, None, None, None, 5],
        "target": [0, 1, 0, 1, 0],
    })


@pytest.fixture
def missing_csv(missing_df):
    """Create a temporary CSV with missing data."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        missing_df.to_csv(f, index=False)
        return Path(f.name)


class TestDataProfiler:
    """Test suite for DataProfiler."""

    def test_profile_basic(self, imbalanced_csv):
        """Test basic profiling."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        assert "dataset" in profile
        assert "target" in profile
        assert "columns" in profile
        assert "leakage_checks" in profile
        assert "split_recommendation" in profile

    def test_dataset_stats(self, imbalanced_csv):
        """Test dataset statistics."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        assert profile["dataset"]["n_rows"] == 100
        assert profile["dataset"]["n_cols"] == 2
        assert profile["dataset"]["task"] == "binary"
        assert profile["dataset"]["n_classes"] == 2

    def test_imbalance_detection(self, imbalanced_csv):
        """Test class imbalance detection."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        assert profile["target"]["imbalance_ratio"] == 9.0
        # Should suggest appropriate metrics for imbalanced data
        assert "f1" in profile["target"]["suggested_metrics"]

    def test_missing_value_detection(self, missing_csv):
        """Test missing value detection."""
        loader = DatasetLoader(missing_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        columns_by_name = {c["name"]: c for c in profile["columns"]}

        assert columns_by_name["complete"]["missing_pct"] == 0.0
        assert columns_by_name["some_missing"]["missing_pct"] == 0.4
        assert columns_by_name["mostly_missing"]["missing_pct"] == 0.8

    def test_column_should_drop(self, missing_csv):
        """Test column drop recommendation."""
        loader = DatasetLoader(missing_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        columns_by_name = {c["name"]: c for c in profile["columns"]}

        # mostly_missing (80%) should NOT be marked for drop (threshold is 95%)
        assert columns_by_name["mostly_missing"]["should_drop"] is False
        assert columns_by_name["mostly_missing"]["high_missing"] is True

    def test_split_recommendation(self, imbalanced_csv):
        """Test split strategy recommendation."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        # Should recommend stratified k-fold for basic tabular data
        assert "method" in profile["split_recommendation"]
        assert "rationale" in profile["split_recommendation"]

    def test_summary_for_llm(self, imbalanced_csv):
        """Test LLM summary generation."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profiler.profile()

        summary = profiler.get_summary_for_llm()

        assert isinstance(summary, str)
        assert "100" in summary  # row count
        assert "binary" in summary.lower()  # task type

    def test_save_profile(self, imbalanced_csv, tmp_path):
        """Test saving profile to JSON."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profiler.profile()

        output_path = tmp_path / "profile.json"
        profiler.save(output_path)

        assert output_path.exists()

        # Verify it's valid JSON
        import json
        with open(output_path) as f:
            loaded = json.load(f)
            assert "dataset" in loaded

    def test_warnings_generated(self, imbalanced_csv):
        """Test that appropriate warnings are generated."""
        loader = DatasetLoader(imbalanced_csv, "target").load()
        profiler = DataProfiler(loader)
        profile = profiler.profile()

        # Should have imbalance warning
        assert len(profile["warnings"]) > 0
        has_imbalance_warning = any("imbalance" in w.lower() for w in profile["warnings"])
        assert has_imbalance_warning
