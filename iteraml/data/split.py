"""Split strategies for cross-validation and train/test splits."""

from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from iteraml.config import DEFAULT_CV_FOLDS, DEFAULT_RANDOM_SEED
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class SplitManager:
    """Manage train/test splitting and cross-validation strategies."""

    def __init__(
        self,
        split_type: str = "stratified_kfold",
        n_folds: int = DEFAULT_CV_FOLDS,
        seed: int = DEFAULT_RANDOM_SEED,
        time_column: str | None = None,
        group_column: str | None = None,
        test_size: float = 0.2,
    ):
        """
        Initialize the split manager.

        Args:
            split_type: Type of split ('stratified_kfold', 'time_split', 'group_kfold').
            n_folds: Number of cross-validation folds.
            seed: Random seed for reproducibility.
            time_column: Column name for time-based splits.
            group_column: Column name for group-based splits.
            test_size: Fraction of data for test set (used in holdout).
        """
        self.split_type = split_type
        self.n_folds = n_folds
        self.seed = seed
        self.time_column = time_column
        self.group_column = group_column
        self.test_size = test_size

        self._validate_config()

    def _validate_config(self) -> None:
        """Validate split configuration."""
        valid_types = ["stratified_kfold", "time_split", "group_kfold"]
        if self.split_type not in valid_types:
            raise ValueError(f"Invalid split_type: {self.split_type}. Must be one of {valid_types}")

        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {self.n_folds}")

        if not 0 < self.test_size < 1:
            raise ValueError(f"test_size must be between 0 and 1, got {self.test_size}")

    def get_cv_splitter(
        self,
        X: pd.DataFrame | None = None,
        y: pd.Series | None = None,
    ) -> Any:
        """
        Get the cross-validation splitter object.

        Args:
            X: Feature DataFrame (needed for time/group splits).
            y: Target Series.

        Returns:
            sklearn cross-validator object.
        """
        if self.split_type == "stratified_kfold":
            return StratifiedKFold(
                n_splits=self.n_folds,
                shuffle=True,
                random_state=self.seed,
            )

        elif self.split_type == "time_split":
            return TimeSeriesSplit(n_splits=self.n_folds)

        elif self.split_type == "group_kfold":
            return GroupKFold(n_splits=self.n_folds)

        else:
            raise ValueError(f"Unknown split type: {self.split_type}")

    def get_cv_indices(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """
        Generate cross-validation train/validation indices.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            groups: Group labels for group-based splits.

        Yields:
            Tuples of (train_indices, val_indices).
        """
        splitter = self.get_cv_splitter(X, y)

        if self.split_type == "time_split":
            # Sort by time column if available
            if self.time_column and self.time_column in X.columns:
                sort_idx = np.argsort(pd.to_datetime(X[self.time_column]).values)
                X_sorted = X.iloc[sort_idx]
                y_sorted = y.iloc[sort_idx]

                for train_idx, val_idx in splitter.split(X_sorted, y_sorted):
                    # Map back to original indices
                    yield sort_idx[train_idx], sort_idx[val_idx]
            else:
                yield from splitter.split(X, y)

        elif self.split_type == "group_kfold":
            if groups is None:
                if self.group_column and self.group_column in X.columns:
                    groups = X[self.group_column]
                else:
                    raise ValueError(
                        "group_kfold requires groups. Provide groups parameter "
                        "or set group_column in SplitManager."
                    )
            yield from splitter.split(X, y, groups)

        else:
            yield from splitter.split(X, y)

    def train_test_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            groups: Group labels for group-aware splits.

        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        if self.split_type == "time_split":
            # Time-based split: use last test_size fraction as test
            if self.time_column and self.time_column in X.columns:
                sort_idx = np.argsort(pd.to_datetime(X[self.time_column]).values)
                X_sorted = X.iloc[sort_idx].reset_index(drop=True)
                y_sorted = y.iloc[sort_idx].reset_index(drop=True)
            else:
                X_sorted = X.reset_index(drop=True)
                y_sorted = y.reset_index(drop=True)

            split_point = int(len(X_sorted) * (1 - self.test_size))
            X_train = X_sorted.iloc[:split_point]
            X_test = X_sorted.iloc[split_point:]
            y_train = y_sorted.iloc[:split_point]
            y_test = y_sorted.iloc[split_point:]

            return X_train, X_test, y_train, y_test

        elif self.split_type == "group_kfold":
            # Group-aware split: ensure groups don't span train/test
            if groups is None:
                if self.group_column and self.group_column in X.columns:
                    groups = X[self.group_column]
                else:
                    raise ValueError("group_kfold requires groups.")

            unique_groups = groups.unique()
            np.random.RandomState(self.seed).shuffle(unique_groups)

            split_point = int(len(unique_groups) * (1 - self.test_size))
            train_groups = set(unique_groups[:split_point])

            train_mask = groups.isin(train_groups)
            X_train = X[train_mask]
            X_test = X[~train_mask]
            y_train = y[train_mask]
            y_test = y[~train_mask]

            return X_train, X_test, y_train, y_test

        else:
            # Stratified random split
            return train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.seed,
                stratify=y,
            )

    @classmethod
    def from_profile(
        cls,
        profile: dict[str, Any],
        n_folds: int = DEFAULT_CV_FOLDS,
        seed: int = DEFAULT_RANDOM_SEED,
    ) -> "SplitManager":
        """
        Create a SplitManager from a data profile's recommendation.

        Args:
            profile: Profile dictionary from DataProfiler.
            n_folds: Number of CV folds.
            seed: Random seed.

        Returns:
            Configured SplitManager instance.
        """
        rec = profile.get("split_recommendation", {})
        split_type = rec.get("method", "stratified_kfold")
        time_column = rec.get("time_column")
        group_column = rec.get("group_column")

        logger.info(f"Creating SplitManager with {split_type} strategy")

        return cls(
            split_type=split_type,
            n_folds=n_folds,
            seed=seed,
            time_column=time_column,
            group_column=group_column,
        )

    def get_config(self) -> dict[str, Any]:
        """Get split configuration as dictionary."""
        return {
            "split_type": self.split_type,
            "n_folds": self.n_folds,
            "seed": self.seed,
            "time_column": self.time_column,
            "group_column": self.group_column,
            "test_size": self.test_size,
        }
