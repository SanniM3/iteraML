"""Build sklearn pipelines from recipes."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from iteraml.recipes.library import ModelLibrary, TransformLibrary
from iteraml.recipes.schema import PreprocessingConfig, Recipe
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class PipelineBuilder:
    """Build sklearn pipelines from recipe specifications."""

    def __init__(
        self,
        numeric_columns: list[str],
        categorical_columns: list[str],
        text_columns: list[str] | None = None,
        datetime_columns: list[str] | None = None,
        boolean_columns: list[str] | None = None,
        random_state: int = 42,
    ):
        """
        Initialize the pipeline builder.

        Args:
            numeric_columns: List of numeric column names.
            categorical_columns: List of categorical column names.
            text_columns: List of text column names.
            datetime_columns: List of datetime column names.
            boolean_columns: List of boolean column names.
            random_state: Random seed for reproducibility.
        """
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.text_columns = text_columns or []
        self.datetime_columns = datetime_columns or []
        self.boolean_columns = boolean_columns or []
        self.random_state = random_state

    def build(self, recipe: Recipe) -> Pipeline:
        """
        Build a complete sklearn pipeline from a recipe.

        Args:
            recipe: Recipe specification.

        Returns:
            Configured sklearn Pipeline.
        """
        logger.info(f"Building pipeline for {recipe.model.family}")

        # Determine columns to use (excluding dropped columns)
        drop_cols = set(recipe.preprocessing.drop_columns)

        numeric_cols = [c for c in self.numeric_columns if c not in drop_cols]
        categorical_cols = [c for c in self.categorical_columns if c not in drop_cols]
        boolean_cols = [c for c in self.boolean_columns if c not in drop_cols]
        text_cols = [c for c in self.text_columns if c not in drop_cols]
        datetime_cols = [c for c in self.datetime_columns if c not in drop_cols]

        # Build column transformer
        preprocessor = self._build_preprocessor(
            recipe.preprocessing,
            numeric_cols,
            categorical_cols,
            boolean_cols,
            text_cols,
            datetime_cols,
        )

        # Build model
        model = ModelLibrary.create_model(
            family=recipe.model.family,
            params=recipe.model.params,
            class_weight=recipe.model.class_weight,
            random_state=self.random_state,
        )

        # Assemble pipeline
        steps = [("preprocessor", preprocessor)]

        # Add feature selection if specified
        if recipe.preprocessing.feature_selection != "none":
            selector = TransformLibrary.get_feature_selector(
                method=recipe.preprocessing.feature_selection,
                k=recipe.preprocessing.feature_selection_k,
            )
            if selector is not None:
                steps.append(("feature_selection", selector))

        steps.append(("model", model))

        pipeline = Pipeline(steps)
        logger.debug(f"Pipeline built with {len(steps)} steps")

        return pipeline

    def _build_preprocessor(
        self,
        config: PreprocessingConfig,
        numeric_cols: list[str],
        categorical_cols: list[str],
        boolean_cols: list[str],
        text_cols: list[str],
        datetime_cols: list[str],
    ) -> ColumnTransformer:
        """Build the preprocessing ColumnTransformer."""
        transformers = []

        # Numeric pipeline
        if numeric_cols:
            numeric_pipeline = self._build_numeric_pipeline(config)
            transformers.append(("numeric", numeric_pipeline, numeric_cols))

        # Categorical pipeline
        if categorical_cols:
            categorical_pipeline = self._build_categorical_pipeline(config)
            transformers.append(("categorical", categorical_pipeline, categorical_cols))

        # Boolean columns - pass through as-is (convert to int)
        if boolean_cols:
            bool_pipeline = Pipeline([
                ("to_int", FunctionTransformer(
                    lambda X: X.astype(int) if hasattr(X, 'astype') else np.array(X).astype(int),
                    validate=False
                ))
            ])
            transformers.append(("boolean", bool_pipeline, boolean_cols))

        # Text pipeline
        if text_cols and config.text_handling != "none":
            # For text, we handle each column separately
            for col in text_cols:
                text_pipeline = self._build_text_pipeline(config)
                transformers.append((f"text_{col}", text_pipeline, [col]))

        # Datetime pipeline
        if datetime_cols and config.datetime_handling != "none":
            datetime_pipeline = self._build_datetime_pipeline(config)
            transformers.append(("datetime", datetime_pipeline, datetime_cols))

        # Handle remainder (drop or passthrough)
        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",  # Drop any columns not specified
            verbose_feature_names_out=False,
        )

    def _build_numeric_pipeline(self, config: PreprocessingConfig) -> Pipeline:
        """Build pipeline for numeric columns."""
        steps = []

        # Imputation
        imputer = TransformLibrary.get_imputer(
            strategy=config.missing_strategy,
            fill_value=config.missing_fill_value,
        )
        steps.append(("imputer", imputer))

        # Outlier handling
        if config.outlier_handling != "none":
            outlier_handler = self._get_outlier_handler(
                method=config.outlier_handling,
                percentile=config.outlier_percentile,
            )
            steps.append(("outlier", outlier_handler))

        # Scaling
        scaler = TransformLibrary.get_scaler(config.scaling)
        if scaler is not None:
            steps.append(("scaler", scaler))

        # Polynomial features (if degree > 1)
        if config.polynomial_degree > 1:
            from sklearn.preprocessing import PolynomialFeatures
            poly = PolynomialFeatures(
                degree=config.polynomial_degree,
                include_bias=False,
                interaction_only=False,
            )
            steps.append(("polynomial", poly))

        return Pipeline(steps)

    def _build_categorical_pipeline(self, config: PreprocessingConfig) -> Pipeline:
        """Build pipeline for categorical columns."""
        steps = []

        # Imputation (most frequent for categorical)
        cat_imputer = TransformLibrary.get_imputer(strategy="most_frequent")
        steps.append(("imputer", cat_imputer))

        # Encoding
        encoder = TransformLibrary.get_categorical_encoder(
            method=config.categorical_encoding,
        )
        steps.append(("encoder", encoder))

        return Pipeline(steps)

    def _build_text_pipeline(self, config: PreprocessingConfig) -> Pipeline:
        """Build pipeline for text columns."""
        steps = []

        # Fill missing with empty string
        steps.append(("fill_na", FunctionTransformer(
            lambda X: np.where(pd.isna(X), "", X),
            validate=False
        )))

        # Flatten to 1D array for vectorizer
        steps.append(("flatten", FunctionTransformer(
            lambda X: X.ravel() if hasattr(X, 'ravel') else np.array(X).ravel(),
            validate=False
        )))

        # Vectorizer
        vectorizer = TransformLibrary.get_text_vectorizer(
            method=config.text_handling,
            max_features=config.tfidf_max_features,
        )
        if vectorizer is not None:
            steps.append(("vectorizer", vectorizer))

        return Pipeline(steps)

    def _build_datetime_pipeline(self, config: PreprocessingConfig) -> Pipeline:
        """Build pipeline for datetime columns."""
        steps = []

        if config.datetime_handling == "expand_parts":
            # Extract year, month, day, day of week, hour
            steps.append(("expand", FunctionTransformer(
                self._expand_datetime_parts,
                validate=False
            )))
        elif config.datetime_handling == "cyclical":
            # Create cyclical encodings
            steps.append(("cyclical", FunctionTransformer(
                self._cyclical_datetime_encoding,
                validate=False
            )))

        return Pipeline(steps)

    def _get_outlier_handler(self, method: str, percentile: float) -> FunctionTransformer:
        """Get outlier handling transformer."""
        if method == "clip":
            def clip_outliers(X):
                X = np.array(X)
                lower = np.nanpercentile(X, percentile * 100, axis=0)
                upper = np.nanpercentile(X, (1 - percentile) * 100, axis=0)
                return np.clip(X, lower, upper)
            return FunctionTransformer(clip_outliers, validate=False)

        elif method == "winsorize":
            def winsorize(X):
                from scipy import stats
                X = np.array(X)
                return stats.mstats.winsorize(X, limits=[percentile, percentile], axis=0)
            return FunctionTransformer(winsorize, validate=False)

        else:
            return FunctionTransformer(validate=False)  # passthrough

    @staticmethod
    def _expand_datetime_parts(X: np.ndarray) -> np.ndarray:
        """Expand datetime to numeric parts."""
        results = []

        for col_idx in range(X.shape[1] if X.ndim > 1 else 1):
            col = X[:, col_idx] if X.ndim > 1 else X

            # Convert to datetime
            try:
                dt = pd.to_datetime(col, errors="coerce")
            except Exception:
                dt = pd.Series([pd.NaT] * len(col))

            # Extract parts
            year = dt.dt.year.fillna(0).values
            month = dt.dt.month.fillna(0).values
            day = dt.dt.day.fillna(0).values
            dayofweek = dt.dt.dayofweek.fillna(0).values
            hour = dt.dt.hour.fillna(0).values

            results.extend([year, month, day, dayofweek, hour])

        return np.column_stack(results) if results else np.zeros((len(X), 1))

    @staticmethod
    def _cyclical_datetime_encoding(X: np.ndarray) -> np.ndarray:
        """Create cyclical datetime features."""
        results = []

        for col_idx in range(X.shape[1] if X.ndim > 1 else 1):
            col = X[:, col_idx] if X.ndim > 1 else X

            try:
                dt = pd.to_datetime(col, errors="coerce")
            except Exception:
                dt = pd.Series([pd.NaT] * len(col))

            # Month cyclical
            month = dt.dt.month.fillna(1).values
            month_sin = np.sin(2 * np.pi * month / 12)
            month_cos = np.cos(2 * np.pi * month / 12)

            # Day of week cyclical
            dow = dt.dt.dayofweek.fillna(0).values
            dow_sin = np.sin(2 * np.pi * dow / 7)
            dow_cos = np.cos(2 * np.pi * dow / 7)

            # Hour cyclical
            hour = dt.dt.hour.fillna(0).values
            hour_sin = np.sin(2 * np.pi * hour / 24)
            hour_cos = np.cos(2 * np.pi * hour / 24)

            results.extend([month_sin, month_cos, dow_sin, dow_cos, hour_sin, hour_cos])

        return np.column_stack(results) if results else np.zeros((len(X), 1))

    @classmethod
    def from_loader(
        cls,
        loader: Any,
        random_state: int = 42,
    ) -> "PipelineBuilder":
        """
        Create a PipelineBuilder from a DatasetLoader.

        Args:
            loader: DatasetLoader instance.
            random_state: Random seed.

        Returns:
            Configured PipelineBuilder.
        """
        return cls(
            numeric_columns=loader.get_numeric_columns(),
            categorical_columns=loader.get_categorical_columns(),
            text_columns=loader.get_text_columns(),
            datetime_columns=loader.get_datetime_columns(),
            boolean_columns=loader.get_boolean_columns(),
            random_state=random_state,
        )
