"""Tests for recipe schema and validation."""

import pytest
from pydantic import ValidationError

from iteraml.recipes.schema import (
    EvaluationConfig,
    ModelConfig,
    PreprocessingConfig,
    Recipe,
)
from iteraml.recipes.validator import RecipeValidator


class TestPreprocessingConfig:
    """Test suite for PreprocessingConfig."""

    def test_defaults(self):
        """Test default values."""
        config = PreprocessingConfig()

        assert config.missing_strategy == "median"
        assert config.scaling == "standard"
        assert config.categorical_encoding == "onehot"

    def test_valid_strategies(self):
        """Test valid imputation strategies."""
        for strategy in ["mean", "median", "most_frequent", "constant"]:
            config = PreprocessingConfig(missing_strategy=strategy)
            assert config.missing_strategy == strategy

    def test_invalid_strategy_raises(self):
        """Test that invalid strategy raises error."""
        with pytest.raises(ValidationError):
            PreprocessingConfig(missing_strategy="invalid")

    def test_valid_scaling(self):
        """Test valid scaling methods."""
        for scaling in ["standard", "minmax", "robust", "none"]:
            config = PreprocessingConfig(scaling=scaling)
            assert config.scaling == scaling

    def test_polynomial_degree_bounds(self):
        """Test polynomial degree validation."""
        # Valid
        PreprocessingConfig(polynomial_degree=0)
        PreprocessingConfig(polynomial_degree=1)
        PreprocessingConfig(polynomial_degree=2)

        # Invalid
        with pytest.raises(ValidationError):
            PreprocessingConfig(polynomial_degree=-1)

        with pytest.raises(ValidationError):
            PreprocessingConfig(polynomial_degree=3)


class TestModelConfig:
    """Test suite for ModelConfig."""

    def test_valid_families(self):
        """Test valid model families."""
        valid_families = [
            "logistic_regression",
            "random_forest",
            "gradient_boosting",
            "decision_tree",
            "svm",
            "knn",
            "naive_bayes",
        ]

        for family in valid_families:
            config = ModelConfig(family=family)
            assert config.family == family

    def test_invalid_family_raises(self):
        """Test that invalid family raises error."""
        with pytest.raises(ValidationError):
            ModelConfig(family="invalid_model")

    def test_params_within_bounds(self):
        """Test that params are validated against bounds."""
        # Valid params
        ModelConfig(
            family="logistic_regression",
            params={"C": 1.0, "max_iter": 1000}
        )

        # Out of bounds
        with pytest.raises(ValidationError):
            ModelConfig(
                family="logistic_regression",
                params={"C": 10000.0}  # max is 1000
            )

    def test_class_weight_options(self):
        """Test class weight options."""
        ModelConfig(family="logistic_regression", class_weight="balanced")
        ModelConfig(family="logistic_regression", class_weight="none")

        with pytest.raises(ValidationError):
            ModelConfig(family="logistic_regression", class_weight="invalid")


class TestEvaluationConfig:
    """Test suite for EvaluationConfig."""

    def test_defaults(self):
        """Test default values."""
        config = EvaluationConfig()

        assert config.cv_folds == 5
        assert config.split_type == "stratified_kfold"

    def test_cv_folds_bounds(self):
        """Test CV folds validation."""
        EvaluationConfig(cv_folds=2)
        EvaluationConfig(cv_folds=10)

        with pytest.raises(ValidationError):
            EvaluationConfig(cv_folds=1)

        with pytest.raises(ValidationError):
            EvaluationConfig(cv_folds=11)

    def test_group_kfold_requires_column(self):
        """Test that group_kfold requires group_column."""
        with pytest.raises(ValidationError):
            EvaluationConfig(split_type="group_kfold")

        # Should work with column specified
        EvaluationConfig(split_type="group_kfold", group_column="group_id")


class TestRecipe:
    """Test suite for Recipe."""

    def test_baseline_recipes(self):
        """Test baseline recipe creation."""
        baselines = Recipe.get_baselines()

        assert len(baselines) == 3

        # Check types
        for recipe in baselines:
            assert isinstance(recipe, Recipe)
            assert recipe.recipe_id is not None

    def test_baseline_dummy(self):
        """Test dummy baseline."""
        recipe = Recipe.baseline_dummy()

        assert recipe.model.family == "dummy"
        assert "most_frequent" in str(recipe.model.params.get("strategy"))

    def test_baseline_logreg(self):
        """Test logistic regression baseline."""
        recipe = Recipe.baseline_logreg()

        assert recipe.model.family == "logistic_regression"
        assert recipe.preprocessing.scaling == "standard"

    def test_baseline_rf(self):
        """Test random forest baseline."""
        recipe = Recipe.baseline_rf()

        assert recipe.model.family == "random_forest"
        assert recipe.preprocessing.scaling == "none"  # RF doesn't need scaling

    def test_to_dict(self):
        """Test recipe serialization."""
        recipe = Recipe.baseline_logreg()
        d = recipe.to_dict()

        assert isinstance(d, dict)
        assert "preprocessing" in d
        assert "model" in d
        assert "evaluation" in d

    def test_log_loss_sets_maximize_false(self):
        """Test that log_loss metric sets maximize=False."""
        recipe = Recipe(
            model=ModelConfig(family="logistic_regression"),
            primary_metric="log_loss",
        )

        assert recipe.maximize is False


class TestRecipeValidator:
    """Test suite for RecipeValidator."""

    def test_validate_valid_recipe(self):
        """Test validating a valid recipe."""
        validator = RecipeValidator()
        recipe = Recipe.baseline_logreg()

        is_valid, errors = validator.validate(recipe)

        assert is_valid
        assert len(errors) == 0

    def test_validate_from_dict(self):
        """Test validating from dictionary."""
        validator = RecipeValidator()

        recipe_dict = {
            "model": {
                "family": "random_forest",
                "params": {"n_estimators": 100},
            },
        }

        is_valid, errors = validator.validate(recipe_dict)
        assert is_valid

    def test_validate_invalid_dict(self):
        """Test validating invalid dictionary."""
        validator = RecipeValidator()

        recipe_dict = {
            "model": {
                "family": "invalid_model",
            },
        }

        is_valid, errors = validator.validate(recipe_dict)
        assert not is_valid
        assert len(errors) > 0

    def test_auto_correct_params(self):
        """Test auto-correction of hyperparameters."""
        validator = RecipeValidator()

        recipe_dict = {
            "model": {
                "family": "logistic_regression",
                "params": {"C": 10000.0},  # Out of bounds
            },
        }

        corrected = validator.auto_correct(recipe_dict)

        # Should be clipped to max (1000)
        assert corrected["model"]["params"]["C"] == 1000.0

    def test_validate_batch(self):
        """Test batch validation."""
        validator = RecipeValidator()

        recipes = [
            {"model": {"family": "logistic_regression"}},
            {"model": {"family": "random_forest"}},
            {"model": {"family": "invalid"}},  # Invalid
        ]

        valid, invalid = validator.validate_batch(recipes)

        assert len(valid) == 2
        assert len(invalid) == 1
