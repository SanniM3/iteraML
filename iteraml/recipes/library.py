"""Registry of allowed models and transforms."""

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from iteraml.config import HYPERPARAMETER_BOUNDS
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class ModelLibrary:
    """Registry of available ML models and their configurations."""

    # Model class mapping
    _models: dict[str, type] = {
        "dummy": DummyClassifier,
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": HistGradientBoostingClassifier,
        "decision_tree": DecisionTreeClassifier,
        "svm": SVC,
        "knn": KNeighborsClassifier,
        "naive_bayes": GaussianNB,
        "extra_trees": ExtraTreesClassifier,
        "adaboost": AdaBoostClassifier,
    }

    # Default parameters for each model
    _defaults: dict[str, dict[str, Any]] = {
        "dummy": {"strategy": "most_frequent"},
        "logistic_regression": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        "random_forest": {"n_estimators": 100, "max_depth": 10, "n_jobs": -1},
        "gradient_boosting": {"max_iter": 100, "max_depth": 6, "learning_rate": 0.1},
        "decision_tree": {"max_depth": 10, "min_samples_split": 5},
        "svm": {"C": 1.0, "kernel": "rbf", "probability": True},
        "knn": {"n_neighbors": 5},
        "naive_bayes": {},
        "extra_trees": {"n_estimators": 100, "max_depth": 10, "n_jobs": -1},
        "adaboost": {"n_estimators": 50, "learning_rate": 1.0},
    }

    @classmethod
    def get_model_class(cls, family: str) -> type:
        """
        Get the model class for a family name.

        Args:
            family: Model family name.

        Returns:
            Model class.

        Raises:
            ValueError: If family not found.
        """
        if family not in cls._models:
            raise ValueError(
                f"Unknown model family: {family}. Available: {list(cls._models.keys())}"
            )
        return cls._models[family]

    @classmethod
    def create_model(
        cls,
        family: str,
        params: dict[str, Any] | None = None,
        class_weight: str = "none",
        random_state: int = 42,
    ) -> Any:
        """
        Create a model instance with given parameters.

        Args:
            family: Model family name.
            params: Model hyperparameters.
            class_weight: 'balanced' or 'none'.
            random_state: Random seed.

        Returns:
            Configured model instance.
        """
        model_class = cls.get_model_class(family)
        default_params = cls._defaults.get(family, {}).copy()

        # Merge user params with defaults
        if params:
            default_params.update(params)

        # Add random_state if supported
        if cls._supports_random_state(family):
            default_params["random_state"] = random_state

        # Handle class weight
        if class_weight == "balanced" and cls._supports_class_weight(family):
            default_params["class_weight"] = "balanced"

        logger.debug(f"Creating {family} with params: {default_params}")

        return model_class(**default_params)

    @classmethod
    def _supports_random_state(cls, family: str) -> bool:
        """Check if model supports random_state parameter."""
        no_random_state = {"knn", "naive_bayes"}
        return family not in no_random_state

    @classmethod
    def _supports_class_weight(cls, family: str) -> bool:
        """Check if model supports class_weight parameter."""
        with_class_weight = {
            "logistic_regression",
            "random_forest",
            "decision_tree",
            "svm",
            "extra_trees",
        }
        return family in with_class_weight

    @classmethod
    def get_available_families(cls) -> list[str]:
        """Get list of available model families."""
        return list(cls._models.keys())

    @classmethod
    def get_param_bounds(cls, family: str) -> dict[str, tuple[float, float]]:
        """Get hyperparameter bounds for a model family."""
        return HYPERPARAMETER_BOUNDS.get(family, {})

    @classmethod
    def get_default_params(cls, family: str) -> dict[str, Any]:
        """Get default parameters for a model family."""
        return cls._defaults.get(family, {}).copy()

    @classmethod
    def try_import_xgboost(cls) -> bool:
        """Try to import XGBoost and register if available."""
        try:
            from xgboost import XGBClassifier

            cls._models["xgboost"] = XGBClassifier
            cls._defaults["xgboost"] = {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "use_label_encoder": False,
                "eval_metric": "logloss",
            }
            logger.info("XGBoost available")
            return True
        except ImportError:
            logger.debug("XGBoost not available")
            return False

    @classmethod
    def try_import_lightgbm(cls) -> bool:
        """Try to import LightGBM and register if available."""
        try:
            from lightgbm import LGBMClassifier

            cls._models["lightgbm"] = LGBMClassifier
            cls._defaults["lightgbm"] = {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "verbose": -1,
            }
            logger.info("LightGBM available")
            return True
        except ImportError:
            logger.debug("LightGBM not available")
            return False

    @classmethod
    def initialize_optional_models(cls) -> dict[str, bool]:
        """Initialize optional model libraries."""
        return {
            "xgboost": cls.try_import_xgboost(),
            "lightgbm": cls.try_import_lightgbm(),
        }


class TransformLibrary:
    """Registry of available preprocessing transforms."""

    # Imputation strategies
    IMPUTATION_STRATEGIES = {
        "mean": "mean",
        "median": "median",
        "most_frequent": "most_frequent",
        "constant": "constant",
    }

    # Scaling methods
    SCALING_METHODS = {
        "standard": "sklearn.preprocessing.StandardScaler",
        "minmax": "sklearn.preprocessing.MinMaxScaler",
        "robust": "sklearn.preprocessing.RobustScaler",
        "none": None,
    }

    # Categorical encoders
    CATEGORICAL_ENCODERS = {
        "onehot": "sklearn.preprocessing.OneHotEncoder",
        "ordinal": "sklearn.preprocessing.OrdinalEncoder",
        "target_encoding": "category_encoders.TargetEncoder",  # Optional
    }

    @classmethod
    def get_imputer(cls, strategy: str, fill_value: Any = None) -> Any:
        """
        Get an imputer instance.

        Args:
            strategy: Imputation strategy.
            fill_value: Fill value for constant strategy.

        Returns:
            SimpleImputer instance.
        """
        from sklearn.impute import SimpleImputer

        if strategy not in cls.IMPUTATION_STRATEGIES:
            raise ValueError(f"Unknown imputation strategy: {strategy}")

        params = {"strategy": strategy}
        if strategy == "constant" and fill_value is not None:
            params["fill_value"] = fill_value

        return SimpleImputer(**params)

    @classmethod
    def get_scaler(cls, method: str) -> Any:
        """
        Get a scaler instance.

        Args:
            method: Scaling method.

        Returns:
            Scaler instance or None.
        """
        if method == "none" or method is None:
            return None

        if method == "standard":
            from sklearn.preprocessing import StandardScaler
            return StandardScaler()
        elif method == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            return MinMaxScaler()
        elif method == "robust":
            from sklearn.preprocessing import RobustScaler
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")

    @classmethod
    def get_categorical_encoder(
        cls,
        method: str,
        handle_unknown: str = "ignore",
    ) -> Any:
        """
        Get a categorical encoder instance.

        Args:
            method: Encoding method.
            handle_unknown: How to handle unknown categories.

        Returns:
            Encoder instance.
        """
        if method == "onehot":
            from sklearn.preprocessing import OneHotEncoder
            return OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False)
        elif method == "ordinal":
            from sklearn.preprocessing import OrdinalEncoder
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        elif method == "target_encoding":
            # Use sklearn's TargetEncoder (available in sklearn 1.3+)
            try:
                from sklearn.preprocessing import TargetEncoder
                return TargetEncoder(smooth="auto")
            except ImportError:
                # Fallback to ordinal if target encoder not available
                logger.warning("TargetEncoder not available, falling back to ordinal")
                from sklearn.preprocessing import OrdinalEncoder
                return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            raise ValueError(f"Unknown categorical encoding method: {method}")

    @classmethod
    def get_text_vectorizer(cls, method: str, max_features: int = 1000) -> Any:
        """
        Get a text vectorizer instance.

        Args:
            method: Vectorization method.
            max_features: Maximum number of features.

        Returns:
            Vectorizer instance or None.
        """
        if method == "none" or method is None:
            return None

        if method == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            return TfidfVectorizer(max_features=max_features, stop_words="english")
        else:
            raise ValueError(f"Unknown text vectorization method: {method}")

    @classmethod
    def get_feature_selector(
        cls,
        method: str,
        k: int | None = None,
        threshold: float = 0.0,
    ) -> Any:
        """
        Get a feature selector instance.

        Args:
            method: Selection method.
            k: Number of features to select (for mutual_info).
            threshold: Variance threshold.

        Returns:
            Selector instance or None.
        """
        if method == "none" or method is None:
            return None

        if method == "variance_threshold":
            from sklearn.feature_selection import VarianceThreshold
            return VarianceThreshold(threshold=threshold)
        elif method == "mutual_info":
            from sklearn.feature_selection import SelectKBest, mutual_info_classif
            k_val = k if k is not None else 10
            return SelectKBest(mutual_info_classif, k=k_val)
        else:
            raise ValueError(f"Unknown feature selection method: {method}")
