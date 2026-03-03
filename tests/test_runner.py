"""Tests for experiment runner functionality."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iteraml.data.loader import DatasetLoader
from iteraml.data.split import SplitManager
from iteraml.recipes.schema import Recipe
from iteraml.runner.artifacts import ArtifactManager
from iteraml.runner.evaluator import Evaluator
from iteraml.runner.pipeline_builder import PipelineBuilder


@pytest.fixture
def classification_df():
    """Create a simple classification dataset."""
    np.random.seed(42)
    n_samples = 100

    return pd.DataFrame({
        "numeric1": np.random.randn(n_samples),
        "numeric2": np.random.randn(n_samples) * 2,
        "categorical1": np.random.choice(["a", "b", "c"], n_samples),
        "categorical2": np.random.choice(["x", "y"], n_samples),
        "target": np.random.choice([0, 1], n_samples),
    })


@pytest.fixture
def classification_csv(classification_df):
    """Create a temporary CSV file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        classification_df.to_csv(f, index=False)
        return Path(f.name)


@pytest.fixture
def loader(classification_csv):
    """Create a loaded DatasetLoader."""
    return DatasetLoader(classification_csv, "target").load()


class TestPipelineBuilder:
    """Test suite for PipelineBuilder."""

    def test_build_from_loader(self, loader):
        """Test building pipeline builder from loader."""
        builder = PipelineBuilder.from_loader(loader)

        assert len(builder.numeric_columns) == 2
        assert len(builder.categorical_columns) == 2

    def test_build_logreg_pipeline(self, loader):
        """Test building logistic regression pipeline."""
        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_logreg()

        pipeline = builder.build(recipe)

        assert pipeline is not None
        assert "preprocessor" in pipeline.named_steps
        assert "model" in pipeline.named_steps

    def test_build_rf_pipeline(self, loader):
        """Test building random forest pipeline."""
        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_rf()

        pipeline = builder.build(recipe)

        assert pipeline is not None

    def test_pipeline_fit_predict(self, loader):
        """Test that pipeline can fit and predict."""
        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_logreg()
        pipeline = builder.build(recipe)

        # Should be able to fit
        pipeline.fit(loader.X, loader.y)

        # Should be able to predict
        predictions = pipeline.predict(loader.X)
        assert len(predictions) == len(loader.y)

    def test_drop_columns(self, loader):
        """Test dropping columns from recipe."""
        builder = PipelineBuilder.from_loader(loader)

        recipe = Recipe(
            preprocessing={"drop_columns": ["numeric2"]},
            model={"family": "logistic_regression"},
        )

        pipeline = builder.build(recipe)
        pipeline.fit(loader.X, loader.y)

        # Should still work without the dropped column
        predictions = pipeline.predict(loader.X)
        assert len(predictions) == len(loader.y)


class TestEvaluator:
    """Test suite for Evaluator."""

    def test_evaluate_basic(self, loader):
        """Test basic evaluation."""
        split_manager = SplitManager(n_folds=3, seed=42)
        evaluator = Evaluator(
            X=loader.X,
            y=loader.y,
            split_manager=split_manager,
            primary_metric="f1",
        )

        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_logreg()
        pipeline = builder.build(recipe)

        result = evaluator.evaluate(pipeline, recipe)

        assert result.recipe_id == recipe.recipe_id
        assert result.model_family == "logistic_regression"
        assert 0 <= result.primary_score <= 1
        assert "f1" in result.metrics
        assert "accuracy" in result.metrics

    def test_evaluate_returns_predictions(self, loader):
        """Test that evaluation returns predictions."""
        split_manager = SplitManager(n_folds=3, seed=42)
        evaluator = Evaluator(loader.X, loader.y, split_manager)

        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_rf()
        pipeline = builder.build(recipe)

        result = evaluator.evaluate(pipeline, recipe)

        assert result.y_true is not None
        assert result.y_pred is not None
        assert len(result.y_true) == len(result.y_pred)

    def test_evaluate_timing(self, loader):
        """Test that evaluation tracks timing."""
        split_manager = SplitManager(n_folds=2, seed=42)
        evaluator = Evaluator(loader.X, loader.y, split_manager)

        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_logreg()
        pipeline = builder.build(recipe)

        result = evaluator.evaluate(pipeline, recipe)

        assert result.training_time_sec > 0
        assert result.avg_fold_time_sec > 0

    def test_compare_results(self, loader):
        """Test result comparison."""
        split_manager = SplitManager(n_folds=2, seed=42)
        evaluator = Evaluator(loader.X, loader.y, split_manager)
        builder = PipelineBuilder.from_loader(loader)

        results = []
        for recipe in Recipe.get_baselines():
            pipeline = builder.build(recipe)
            result = evaluator.evaluate(pipeline, recipe)
            results.append(result)

        comparison_df = evaluator.compare_results(results)

        assert len(comparison_df) == 3
        assert "model" in comparison_df.columns


class TestSplitManager:
    """Test suite for SplitManager."""

    def test_stratified_kfold(self, loader):
        """Test stratified k-fold split."""
        split_manager = SplitManager(
            split_type="stratified_kfold",
            n_folds=3,
            seed=42,
        )

        folds = list(split_manager.get_cv_indices(loader.X, loader.y))

        assert len(folds) == 3

        for train_idx, val_idx in folds:
            assert len(train_idx) > len(val_idx)
            assert len(set(train_idx) & set(val_idx)) == 0  # No overlap

    def test_train_test_split(self, loader):
        """Test train/test split."""
        split_manager = SplitManager(test_size=0.2, seed=42)

        X_train, X_test, y_train, y_test = split_manager.train_test_split(
            loader.X, loader.y
        )

        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        assert len(X_train) > len(X_test)


class TestArtifactManager:
    """Test suite for ArtifactManager."""

    def test_save_load_model(self, loader, tmp_path):
        """Test saving and loading models."""
        manager = ArtifactManager(tmp_path)

        builder = PipelineBuilder.from_loader(loader)
        recipe = Recipe.baseline_logreg()
        pipeline = builder.build(recipe)
        pipeline.fit(loader.X, loader.y)

        # Save
        model_path = manager.save_model(pipeline, "test_recipe")
        assert model_path.exists()

        # Load
        loaded = manager.load_model(model_path)
        assert loaded is not None

        # Should produce same predictions
        orig_preds = pipeline.predict(loader.X)
        loaded_preds = loaded.predict(loader.X)
        np.testing.assert_array_equal(orig_preds, loaded_preds)

    def test_results_jsonl(self, tmp_path):
        """Test results file management."""
        from iteraml.runner.evaluator import EvaluationResult

        manager = ArtifactManager(tmp_path)

        result = EvaluationResult(
            recipe_id="test_recipe",
            model_family="logistic_regression",
            primary_metric="f1",
            primary_score=0.75,
            primary_score_std=0.05,
        )

        manager.save_result(result, {"model": {"family": "logistic_regression"}})

        results = manager.load_results()
        assert len(results) == 1
        assert results[0]["recipe_id"] == "test_recipe"

    def test_leaderboard(self, tmp_path):
        """Test leaderboard generation."""
        from iteraml.runner.evaluator import EvaluationResult

        manager = ArtifactManager(tmp_path)

        for i, score in enumerate([0.7, 0.8, 0.6]):
            result = EvaluationResult(
                recipe_id=f"recipe_{i}",
                model_family="test",
                primary_metric="f1",
                primary_score=score,
                primary_score_std=0.01,
            )
            manager.save_result(result, {})

        leaderboard = manager.get_leaderboard()

        assert len(leaderboard) == 3
        assert leaderboard.iloc[0]["score"] == 0.8  # Best first

    def test_get_best_result(self, tmp_path):
        """Test getting best result."""
        from iteraml.runner.evaluator import EvaluationResult

        manager = ArtifactManager(tmp_path)

        for i, score in enumerate([0.7, 0.9, 0.6]):
            result = EvaluationResult(
                recipe_id=f"recipe_{i}",
                model_family="test",
                primary_metric="f1",
                primary_score=score,
                primary_score_std=0.01,
            )
            manager.save_result(result, {})

        best = manager.get_best_result()

        assert best is not None
        assert best["primary_score"] == 0.9
        assert best["recipe_id"] == "recipe_1"
