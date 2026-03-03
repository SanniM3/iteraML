"""Pydantic schemas for experiment recipes."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from iteraml.config import (
    DEFAULT_CV_FOLDS,
    DEFAULT_PRIMARY_METRIC,
    HYPERPARAMETER_BOUNDS,
    SUPPORTED_CATEGORICAL_ENCODINGS,
    SUPPORTED_IMPUTATION_STRATEGIES,
    SUPPORTED_METRICS,
    SUPPORTED_MODEL_FAMILIES,
    SUPPORTED_SCALING_METHODS,
    SUPPORTED_SPLIT_TYPES,
)


class PreprocessingConfig(BaseModel):
    """Configuration for data preprocessing."""

    # Missing value handling
    missing_strategy: Literal["mean", "median", "most_frequent", "constant"] = "median"
    missing_fill_value: Any = None  # Used when strategy is "constant"

    # Scaling
    scaling: Literal["standard", "minmax", "robust", "none"] = "standard"

    # Categorical encoding
    categorical_encoding: Literal["onehot", "ordinal", "target_encoding"] = "onehot"

    # Text handling (for text columns)
    text_handling: Literal["tfidf", "none"] = "none"
    tfidf_max_features: int = Field(default=1000, ge=100, le=10000)

    # Datetime handling
    datetime_handling: Literal["expand_parts", "cyclical", "none"] = "expand_parts"

    # Feature interactions
    polynomial_degree: int = Field(default=0, ge=0, le=2)
    interaction_columns: list[str] | None = None

    # Feature selection
    feature_selection: Literal["none", "variance_threshold", "mutual_info"] = "none"
    feature_selection_k: int | None = None  # top k features for mutual_info

    # Outlier handling
    outlier_handling: Literal["none", "clip", "winsorize"] = "none"
    outlier_percentile: float = Field(default=0.01, ge=0.0, le=0.1)

    # Columns to drop (e.g., ID columns)
    drop_columns: list[str] = Field(default_factory=list)

    @field_validator("missing_strategy")
    @classmethod
    def validate_missing_strategy(cls, v: str) -> str:
        if v not in SUPPORTED_IMPUTATION_STRATEGIES:
            raise ValueError(f"Invalid missing_strategy: {v}")
        return v

    @field_validator("scaling")
    @classmethod
    def validate_scaling(cls, v: str) -> str:
        if v not in SUPPORTED_SCALING_METHODS:
            raise ValueError(f"Invalid scaling: {v}")
        return v

    @field_validator("categorical_encoding")
    @classmethod
    def validate_categorical_encoding(cls, v: str) -> str:
        if v not in SUPPORTED_CATEGORICAL_ENCODINGS:
            raise ValueError(f"Invalid categorical_encoding: {v}")
        return v


class ModelConfig(BaseModel):
    """Configuration for the ML model."""

    family: str
    params: dict[str, Any] = Field(default_factory=dict)

    # Class imbalance handling
    class_weight: Literal["balanced", "none"] = "none"

    @field_validator("family")
    @classmethod
    def validate_family(cls, v: str) -> str:
        if v not in SUPPORTED_MODEL_FAMILIES:
            raise ValueError(
                f"Invalid model family: {v}. Must be one of {SUPPORTED_MODEL_FAMILIES}"
            )
        return v

    @model_validator(mode="after")
    def validate_params(self) -> "ModelConfig":
        """Validate hyperparameters are within bounds."""
        bounds = HYPERPARAMETER_BOUNDS.get(self.family, {})

        for param, value in self.params.items():
            if param in bounds:
                min_val, max_val = bounds[param]
                if not (min_val <= value <= max_val):
                    raise ValueError(
                        f"Parameter {param}={value} out of bounds [{min_val}, {max_val}] "
                        f"for model {self.family}"
                    )

        return self


class EvaluationConfig(BaseModel):
    """Configuration for model evaluation."""

    cv_folds: int = Field(default=DEFAULT_CV_FOLDS, ge=2, le=10)
    split_type: Literal["stratified_kfold", "time_split", "group_kfold"] = "stratified_kfold"
    time_column: str | None = None
    group_column: str | None = None

    @field_validator("split_type")
    @classmethod
    def validate_split_type(cls, v: str) -> str:
        if v not in SUPPORTED_SPLIT_TYPES:
            raise ValueError(f"Invalid split_type: {v}")
        return v

    @model_validator(mode="after")
    def validate_columns(self) -> "EvaluationConfig":
        """Validate required columns for split types."""
        if self.split_type == "time_split" and self.time_column is None:
            # Will use default ordering if no time column specified
            pass
        if self.split_type == "group_kfold" and self.group_column is None:
            raise ValueError("group_kfold requires group_column to be specified")
        return self


class ConstraintsConfig(BaseModel):
    """Resource constraints for experiments."""

    max_train_time_sec: int = Field(default=300, ge=10, le=3600)
    memory_limit_mb: int | None = None


class Recipe(BaseModel):
    """Complete experiment recipe specification."""

    recipe_id: str | None = None
    name: str | None = None
    explanation: str | None = None  # Rationale from LLM

    # Core configurations
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    model: ModelConfig
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    # Objective
    primary_metric: str = DEFAULT_PRIMARY_METRIC
    maximize: bool = True

    # Constraints
    constraints: ConstraintsConfig = Field(default_factory=ConstraintsConfig)

    @field_validator("primary_metric")
    @classmethod
    def validate_primary_metric(cls, v: str) -> str:
        if v not in SUPPORTED_METRICS:
            raise ValueError(f"Invalid primary_metric: {v}. Must be one of {SUPPORTED_METRICS}")
        return v

    @model_validator(mode="after")
    def set_maximize(self) -> "Recipe":
        """Set maximize based on metric type."""
        # log_loss should be minimized
        if self.primary_metric == "log_loss":
            self.maximize = False
        return self

    def to_dict(self) -> dict[str, Any]:
        """Convert recipe to dictionary."""
        return self.model_dump(exclude_none=True)

    @classmethod
    def baseline_dummy(cls, primary_metric: str = DEFAULT_PRIMARY_METRIC) -> "Recipe":
        """Create a dummy classifier baseline recipe."""
        return cls(
            recipe_id="baseline_dummy",
            name="Dummy Classifier (Majority Class)",
            explanation="Floor baseline using majority class prediction.",
            preprocessing=PreprocessingConfig(),
            model=ModelConfig(family="dummy", params={"strategy": "most_frequent"}),
            primary_metric=primary_metric,
        )

    @classmethod
    def baseline_logreg(cls, primary_metric: str = DEFAULT_PRIMARY_METRIC) -> "Recipe":
        """Create a logistic regression baseline recipe."""
        return cls(
            recipe_id="baseline_logreg",
            name="Logistic Regression Baseline",
            explanation="Simple linear baseline with standard preprocessing.",
            preprocessing=PreprocessingConfig(
                missing_strategy="median",
                scaling="standard",
                categorical_encoding="onehot",
            ),
            model=ModelConfig(
                family="logistic_regression",
                params={"C": 1.0, "max_iter": 1000},
            ),
            primary_metric=primary_metric,
        )

    @classmethod
    def baseline_rf(cls, primary_metric: str = DEFAULT_PRIMARY_METRIC) -> "Recipe":
        """Create a random forest baseline recipe."""
        return cls(
            recipe_id="baseline_rf",
            name="Random Forest Baseline",
            explanation="Tree-based baseline with default hyperparameters.",
            preprocessing=PreprocessingConfig(
                missing_strategy="median",
                scaling="none",  # RF doesn't need scaling
                categorical_encoding="onehot",
            ),
            model=ModelConfig(
                family="random_forest",
                params={"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2},
            ),
            primary_metric=primary_metric,
        )

    @classmethod
    def get_baselines(cls, primary_metric: str = DEFAULT_PRIMARY_METRIC) -> list["Recipe"]:
        """Get all baseline recipes."""
        return [
            cls.baseline_dummy(primary_metric),
            cls.baseline_logreg(primary_metric),
            cls.baseline_rf(primary_metric),
        ]


# Schema for LLM to understand allowed values
RECIPE_SCHEMA_FOR_LLM = {
    "preprocessing": {
        "missing_strategy": SUPPORTED_IMPUTATION_STRATEGIES,
        "scaling": SUPPORTED_SCALING_METHODS,
        "categorical_encoding": SUPPORTED_CATEGORICAL_ENCODINGS,
        "text_handling": ["tfidf", "none"],
        "datetime_handling": ["expand_parts", "cyclical", "none"],
        "polynomial_degree": [0, 1, 2],
        "feature_selection": ["none", "variance_threshold", "mutual_info"],
        "outlier_handling": ["none", "clip", "winsorize"],
    },
    "model": {
        "families": SUPPORTED_MODEL_FAMILIES,
        "hyperparameter_bounds": HYPERPARAMETER_BOUNDS,
        "class_weight": ["balanced", "none"],
    },
    "evaluation": {
        "cv_folds": [2, 3, 4, 5, 6, 7, 8, 9, 10],
        "split_type": SUPPORTED_SPLIT_TYPES,
    },
    "metrics": SUPPORTED_METRICS,
}
