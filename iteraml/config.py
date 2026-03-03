"""Configuration constants and default settings for IteraML."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# =============================================================================
# Threshold Constants
# =============================================================================

# Data profiling thresholds
HIGH_CARDINALITY_THRESHOLD = 50  # unique values before considering target encoding
NEAR_ZERO_VARIANCE_THRESHOLD = 0.01  # variance ratio cutoff
MISSING_THRESHOLD_HIGH = 0.3  # flag columns with >30% missing
MISSING_THRESHOLD_DROP = 0.95  # drop columns with >95% missing
IMBALANCE_RATIO_SEVERE = 10  # minority:majority ratio considered severe

# Leakage detection
LEAKAGE_CORRELATION_THRESHOLD = 0.95  # correlation with target to flag as suspicious
LEAKAGE_MUTUAL_INFO_THRESHOLD = 0.9  # normalized MI threshold

# =============================================================================
# Hyperparameter Bounds
# =============================================================================

HYPERPARAMETER_BOUNDS = {
    # Logistic Regression
    "logistic_regression": {
        "C": (0.001, 1000.0),
        "max_iter": (100, 2000),
    },
    # Random Forest
    "random_forest": {
        "n_estimators": (10, 500),
        "max_depth": (2, 50),
        "min_samples_split": (2, 20),
        "min_samples_leaf": (1, 10),
    },
    # Gradient Boosting (HistGradientBoosting)
    "gradient_boosting": {
        "max_iter": (50, 500),
        "max_depth": (2, 30),
        "learning_rate": (0.01, 0.5),
        "min_samples_leaf": (1, 50),
    },
    # XGBoost (optional)
    "xgboost": {
        "n_estimators": (50, 500),
        "max_depth": (2, 15),
        "learning_rate": (0.01, 0.3),
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0),
    },
    # LightGBM (optional)
    "lightgbm": {
        "n_estimators": (50, 500),
        "max_depth": (2, 15),
        "learning_rate": (0.01, 0.3),
        "num_leaves": (10, 100),
    },
    # Decision Tree
    "decision_tree": {
        "max_depth": (2, 30),
        "min_samples_split": (2, 20),
        "min_samples_leaf": (1, 10),
    },
    # SVM
    "svm": {
        "C": (0.001, 100.0),
    },
    # KNN
    "knn": {
        "n_neighbors": (1, 50),
    },
    # Naive Bayes (GaussianNB has no tunable hyperparameters by default)
    "naive_bayes": {},
    # Extra Trees
    "extra_trees": {
        "n_estimators": (10, 500),
        "max_depth": (2, 50),
        "min_samples_split": (2, 20),
        "min_samples_leaf": (1, 10),
    },
    # AdaBoost
    "adaboost": {
        "n_estimators": (10, 200),
        "learning_rate": (0.01, 2.0),
    },
}

# =============================================================================
# Default Pipeline Settings
# =============================================================================

DEFAULT_CV_FOLDS = 5
DEFAULT_RANDOM_SEED = 42
DEFAULT_PRIMARY_METRIC = "f1"
DEFAULT_BUDGET_RUNS = 25
DEFAULT_BUDGET_MINUTES = 30

# Stopping conditions
MIN_ITERATIONS = 5  # minimum runs before checking for plateau
MAX_ITERATIONS_WITHOUT_IMPROVEMENT = 3  # consecutive iterations without improvement
PLATEAU_TOLERANCE = 0.001  # score change below this is considered plateau

# =============================================================================
# Supported Options
# =============================================================================

SUPPORTED_METRICS = [
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "balanced_accuracy",
    "accuracy",
    "precision",
    "recall",
]

SUPPORTED_MODEL_FAMILIES = [
    "dummy",
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "decision_tree",
    "svm",
    "knn",
    "naive_bayes",
    "extra_trees",
    "adaboost",
    "xgboost",
    "lightgbm",
]

SUPPORTED_IMPUTATION_STRATEGIES = ["mean", "median", "most_frequent", "constant"]

SUPPORTED_SCALING_METHODS = ["standard", "minmax", "robust", "none"]

SUPPORTED_CATEGORICAL_ENCODINGS = ["onehot", "ordinal", "target_encoding"]

SUPPORTED_SPLIT_TYPES = ["stratified_kfold", "time_split", "group_kfold"]

# =============================================================================
# Column Type Inference
# =============================================================================

INFERRED_TYPES = Literal["numeric", "categorical", "text", "datetime", "id_like", "bool"]


# =============================================================================
# Run Configuration
# =============================================================================


@dataclass
class RunConfig:
    """Configuration for a single pipeline run."""

    data_path: Path
    target_column: str
    primary_metric: str = DEFAULT_PRIMARY_METRIC
    budget_runs: int = DEFAULT_BUDGET_RUNS
    budget_minutes: int = DEFAULT_BUDGET_MINUTES
    seed: int = DEFAULT_RANDOM_SEED
    cv_folds: int = DEFAULT_CV_FOLDS
    output_dir: Path = field(default_factory=lambda: Path("out"))
    redaction_mode: Literal["none", "aggregates_only"] = "aggregates_only"
    openai_model: str = "gpt-4o"

    def __post_init__(self) -> None:
        """Convert string paths to Path objects."""
        if isinstance(self.data_path, str):
            self.data_path = Path(self.data_path)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
