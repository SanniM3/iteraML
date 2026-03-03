"""Model evaluation and metrics computation."""

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from iteraml.data.split import SplitManager
from iteraml.recipes.schema import Recipe
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Results from model evaluation."""

    recipe_id: str
    model_family: str
    primary_metric: str
    primary_score: float
    primary_score_std: float

    # All metrics
    metrics: dict[str, float] = field(default_factory=dict)
    metrics_std: dict[str, float] = field(default_factory=dict)

    # Per-fold scores
    fold_scores: list[dict[str, float]] = field(default_factory=list)

    # Predictions for analysis
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_proba: np.ndarray | None = None

    # Timing
    training_time_sec: float = 0.0
    avg_fold_time_sec: float = 0.0

    # Warnings
    warnings: list[str] = field(default_factory=list)

    # Feature importance (if available)
    feature_importance: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "recipe_id": self.recipe_id,
            "model_family": self.model_family,
            "primary_metric": self.primary_metric,
            "primary_score": round(self.primary_score, 4),
            "primary_score_std": round(self.primary_score_std, 4),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "metrics_std": {k: round(v, 4) for k, v in self.metrics_std.items()},
            "training_time_sec": round(self.training_time_sec, 2),
            "avg_fold_time_sec": round(self.avg_fold_time_sec, 2),
            "warnings": self.warnings,
        }


class Evaluator:
    """Evaluate models using cross-validation."""

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        split_manager: SplitManager,
        primary_metric: str = "f1",
    ):
        """
        Initialize the evaluator.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            split_manager: SplitManager instance.
            primary_metric: Primary metric to optimize.
        """
        self.X = X
        self.y = y
        self.split_manager = split_manager
        self.primary_metric = primary_metric

        # Encode target if needed
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        self.is_binary = self.n_classes == 2

        # For multiclass, we need to handle metric computation differently
        self._y_encoded = self._encode_target(y)

    def _encode_target(self, y: pd.Series) -> np.ndarray:
        """Encode target to numeric if needed."""
        if y.dtype == object or y.dtype.name == "category":
            return pd.factorize(y)[0]
        return y.values

    def evaluate(
        self,
        pipeline: Pipeline,
        recipe: Recipe,
        groups: pd.Series | None = None,
    ) -> EvaluationResult:
        """
        Evaluate a pipeline using cross-validation.

        Args:
            pipeline: sklearn Pipeline to evaluate.
            recipe: Recipe used to build the pipeline.
            groups: Group labels for group-based splits.

        Returns:
            EvaluationResult with metrics and predictions.
        """
        logger.info(f"Evaluating {recipe.model.family} ({recipe.recipe_id})")

        start_time = time.time()
        fold_scores: list[dict[str, float]] = []
        fold_times: list[float] = []
        warnings: list[str] = []

        # Collect predictions across folds
        all_y_true = []
        all_y_pred = []
        all_y_proba = []
        all_indices = []

        # Cross-validation loop
        for fold_idx, (train_idx, val_idx) in enumerate(
            self.split_manager.get_cv_indices(self.X, self.y, groups)
        ):
            fold_start = time.time()

            X_train = self.X.iloc[train_idx]
            X_val = self.X.iloc[val_idx]
            y_train = self.y.iloc[train_idx]
            y_val = self.y.iloc[val_idx]

            try:
                # Fit and predict
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_val)

                # Get probabilities if available
                if hasattr(pipeline, "predict_proba"):
                    y_proba = pipeline.predict_proba(X_val)
                else:
                    y_proba = None

                # Compute fold metrics
                fold_metrics = self._compute_metrics(y_val, y_pred, y_proba)
                fold_scores.append(fold_metrics)

                # Collect predictions
                all_y_true.extend(y_val.values)
                all_y_pred.extend(y_pred)
                all_indices.extend(val_idx)
                if y_proba is not None:
                    all_y_proba.extend(y_proba)

            except Exception as e:
                logger.warning(f"Fold {fold_idx} failed: {e}")
                warnings.append(f"Fold {fold_idx} failed: {str(e)[:100]}")
                continue

            fold_time = time.time() - fold_start
            fold_times.append(fold_time)

        total_time = time.time() - start_time

        # Aggregate metrics
        if not fold_scores:
            logger.error("All folds failed")
            return EvaluationResult(
                recipe_id=recipe.recipe_id or "unknown",
                model_family=recipe.model.family,
                primary_metric=self.primary_metric,
                primary_score=0.0,
                primary_score_std=0.0,
                training_time_sec=total_time,
                warnings=["All folds failed"],
            )

        metrics_mean, metrics_std = self._aggregate_fold_metrics(fold_scores)

        # Get feature importance
        feature_importance = self._extract_feature_importance(pipeline)

        # Check for overfitting
        if metrics_std.get(self.primary_metric, 0) > 0.1:
            warnings.append(
                f"High variance in {self.primary_metric} across folds "
                f"(std={metrics_std[self.primary_metric]:.3f})"
            )

        result = EvaluationResult(
            recipe_id=recipe.recipe_id or "unknown",
            model_family=recipe.model.family,
            primary_metric=self.primary_metric,
            primary_score=metrics_mean.get(self.primary_metric, 0.0),
            primary_score_std=metrics_std.get(self.primary_metric, 0.0),
            metrics=metrics_mean,
            metrics_std=metrics_std,
            fold_scores=fold_scores,
            y_true=np.array(all_y_true),
            y_pred=np.array(all_y_pred),
            y_proba=np.array(all_y_proba) if all_y_proba else None,
            training_time_sec=total_time,
            avg_fold_time_sec=np.mean(fold_times) if fold_times else 0.0,
            warnings=warnings,
            feature_importance=feature_importance,
        )

        logger.info(
            f"  {self.primary_metric}: {result.primary_score:.4f} "
            f"(±{result.primary_score_std:.4f}) in {total_time:.1f}s"
        )

        return result

    def _compute_metrics(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        y_proba: np.ndarray | None,
    ) -> dict[str, float]:
        """Compute all metrics for a single fold."""
        metrics = {}

        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)

        # F1, precision, recall
        if self.is_binary:
            metrics["f1"] = f1_score(y_true, y_pred, average="binary")
            metrics["precision"] = precision_score(y_true, y_pred, average="binary")
            metrics["recall"] = recall_score(y_true, y_pred, average="binary")
        else:
            metrics["f1"] = f1_score(y_true, y_pred, average="weighted")
            metrics["precision"] = precision_score(y_true, y_pred, average="weighted")
            metrics["recall"] = recall_score(y_true, y_pred, average="weighted")

        # Probability-based metrics
        if y_proba is not None:
            try:
                if self.is_binary:
                    # Binary: use probability of positive class
                    y_proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                    metrics["roc_auc"] = roc_auc_score(y_true, y_proba_pos)
                    metrics["pr_auc"] = average_precision_score(y_true, y_proba_pos)
                    metrics["log_loss"] = log_loss(y_true, y_proba)
                else:
                    # Multiclass
                    metrics["roc_auc"] = roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted"
                    )
                    metrics["log_loss"] = log_loss(y_true, y_proba)
            except Exception as e:
                logger.debug(f"Could not compute probability metrics: {e}")

        return metrics

    def _aggregate_fold_metrics(
        self, fold_scores: list[dict[str, float]]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Aggregate metrics across folds."""
        if not fold_scores:
            return {}, {}

        # Get all metric names
        all_metrics = set()
        for scores in fold_scores:
            all_metrics.update(scores.keys())

        means = {}
        stds = {}

        for metric in all_metrics:
            values = [s.get(metric) for s in fold_scores if metric in s]
            if values:
                means[metric] = float(np.mean(values))
                stds[metric] = float(np.std(values))

        return means, stds

    def _extract_feature_importance(
        self, pipeline: Pipeline
    ) -> dict[str, float] | None:
        """Extract feature importance from fitted pipeline."""
        try:
            model = pipeline.named_steps.get("model")
            if model is None:
                return None

            # Check for feature_importances_ (tree-based models)
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_

                # Try to get feature names
                try:
                    preprocessor = pipeline.named_steps.get("preprocessor")
                    if hasattr(preprocessor, "get_feature_names_out"):
                        feature_names = preprocessor.get_feature_names_out()
                    else:
                        feature_names = [f"feature_{i}" for i in range(len(importances))]
                except Exception:
                    feature_names = [f"feature_{i}" for i in range(len(importances))]

                # Sort by importance
                importance_dict = dict(zip(feature_names, importances))
                sorted_importance = dict(
                    sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:20]
                )
                return sorted_importance

            # Check for coef_ (linear models)
            if hasattr(model, "coef_"):
                coef = np.abs(model.coef_)
                if coef.ndim > 1:
                    coef = np.mean(coef, axis=0)

                try:
                    preprocessor = pipeline.named_steps.get("preprocessor")
                    if hasattr(preprocessor, "get_feature_names_out"):
                        feature_names = preprocessor.get_feature_names_out()
                    else:
                        feature_names = [f"feature_{i}" for i in range(len(coef))]
                except Exception:
                    feature_names = [f"feature_{i}" for i in range(len(coef))]

                importance_dict = dict(zip(feature_names, coef))
                sorted_importance = dict(
                    sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:20]
                )
                return sorted_importance

        except Exception as e:
            logger.debug(f"Could not extract feature importance: {e}")

        return None

    def get_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(y_true, y_pred)

    def compare_results(
        self,
        results: list[EvaluationResult],
        metric: str | None = None,
    ) -> pd.DataFrame:
        """
        Compare multiple evaluation results.

        Args:
            results: List of EvaluationResult objects.
            metric: Metric to sort by (default: primary_metric).

        Returns:
            DataFrame with comparison.
        """
        if metric is None:
            metric = self.primary_metric

        rows = []
        for r in results:
            rows.append({
                "recipe_id": r.recipe_id,
                "model": r.model_family,
                f"{metric}_mean": r.metrics.get(metric, 0.0),
                f"{metric}_std": r.metrics_std.get(metric, 0.0),
                "time_sec": r.training_time_sec,
                "warnings": len(r.warnings),
            })

        df = pd.DataFrame(rows)
        df = df.sort_values(f"{metric}_mean", ascending=False)

        return df
