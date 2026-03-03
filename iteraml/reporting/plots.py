"""Visualization utilities for experiment results."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from iteraml.runner.evaluator import EvaluationResult
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)

# Set style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


class PlotGenerator:
    """Generate plots for experiment results."""

    def __init__(self, output_dir: Path | str):
        """
        Initialize the plot generator.

        Args:
            output_dir: Directory to save plots.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_confusion_matrix(
        self,
        result: EvaluationResult,
        class_names: list[str] | None = None,
        save: bool = True,
    ) -> Path | None:
        """
        Plot confusion matrix.

        Args:
            result: Evaluation result with predictions.
            class_names: Optional class labels.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if result.y_true is None or result.y_pred is None:
            logger.warning("No predictions available for confusion matrix")
            return None

        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(result.y_true, result.y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix: {result.model_family} ({result.recipe_id})")

        plt.tight_layout()

        if save:
            path = self.output_dir / f"{result.recipe_id}_confusion_matrix.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"Confusion matrix saved to {path}")
            return path

        return None

    def plot_roc_curve(
        self,
        result: EvaluationResult,
        save: bool = True,
    ) -> Path | None:
        """
        Plot ROC curve.

        Args:
            result: Evaluation result with predictions.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if result.y_true is None or result.y_proba is None:
            logger.warning("No predictions available for ROC curve")
            return None

        from sklearn.metrics import roc_auc_score, roc_curve

        # Get probability of positive class
        if result.y_proba.ndim > 1:
            y_score = result.y_proba[:, 1]
        else:
            y_score = result.y_proba

        fpr, tpr, _ = roc_curve(result.y_true, y_score)
        auc = roc_auc_score(result.y_true, y_score)

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve: {result.model_family} ({result.recipe_id})")
        ax.legend(loc="lower right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save:
            path = self.output_dir / f"{result.recipe_id}_roc_curve.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"ROC curve saved to {path}")
            return path

        return None

    def plot_pr_curve(
        self,
        result: EvaluationResult,
        save: bool = True,
    ) -> Path | None:
        """
        Plot Precision-Recall curve.

        Args:
            result: Evaluation result with predictions.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if result.y_true is None or result.y_proba is None:
            logger.warning("No predictions available for PR curve")
            return None

        from sklearn.metrics import average_precision_score, precision_recall_curve

        # Get probability of positive class
        if result.y_proba.ndim > 1:
            y_score = result.y_proba[:, 1]
        else:
            y_score = result.y_proba

        precision, recall, _ = precision_recall_curve(result.y_true, y_score)
        ap = average_precision_score(result.y_true, y_score)

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(recall, precision, linewidth=2, label=f"PR (AP = {ap:.3f})")

        # Add baseline (proportion of positive class)
        baseline = np.mean(result.y_true)
        ax.axhline(y=baseline, color="gray", linestyle="--", label=f"Baseline ({baseline:.3f})")

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve: {result.model_family} ({result.recipe_id})")
        ax.legend(loc="upper right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if save:
            path = self.output_dir / f"{result.recipe_id}_pr_curve.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"PR curve saved to {path}")
            return path

        return None

    def plot_feature_importance(
        self,
        result: EvaluationResult,
        top_n: int = 15,
        save: bool = True,
    ) -> Path | None:
        """
        Plot feature importance.

        Args:
            result: Evaluation result with feature importance.
            top_n: Number of top features to show.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if result.feature_importance is None:
            logger.warning("No feature importance available")
            return None

        # Get top N features
        importance = dict(
            sorted(result.feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        )

        features = list(importance.keys())
        values = list(importance.values())

        fig, ax = plt.subplots(figsize=(10, 6))

        y_pos = np.arange(len(features))
        ax.barh(y_pos, values, align="center", color=sns.color_palette("husl", len(features)))

        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel("Importance")
        ax.set_title(f"Feature Importance: {result.model_family} ({result.recipe_id})")

        plt.tight_layout()

        if save:
            path = self.output_dir / f"{result.recipe_id}_feature_importance.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"Feature importance saved to {path}")
            return path

        return None

    def plot_leaderboard(
        self,
        results: list[dict[str, Any]],
        metric: str = "primary_score",
        save: bool = True,
    ) -> Path | None:
        """
        Plot leaderboard comparison.

        Args:
            results: List of result dictionaries.
            metric: Metric to compare.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if not results:
            logger.warning("No results to plot")
            return None

        # Sort by score
        sorted_results = sorted(results, key=lambda x: x.get(metric, 0), reverse=True)[:15]

        names = [f"{r.get('model_family', '?')[:10]}\n{r.get('recipe_id', '')[:12]}" 
                 for r in sorted_results]
        scores = [r.get(metric, 0) for r in sorted_results]
        stds = [r.get(f"{metric}_std", r.get("primary_score_std", 0)) for r in sorted_results]

        fig, ax = plt.subplots(figsize=(12, 6))

        x_pos = np.arange(len(names))
        colors = sns.color_palette("husl", len(names))

        bars = ax.bar(x_pos, scores, yerr=stds, capsize=3, color=colors, alpha=0.8)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title("Experiment Leaderboard")

        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.annotate(
                f"{score:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()

        if save:
            path = self.output_dir / "leaderboard.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"Leaderboard saved to {path}")
            return path

        return None

    def plot_learning_curve(
        self,
        results: list[dict[str, Any]],
        save: bool = True,
    ) -> Path | None:
        """
        Plot score progression over experiments.

        Args:
            results: List of result dictionaries in chronological order.
            save: Whether to save the plot.

        Returns:
            Path to saved plot or None.
        """
        if not results:
            return None

        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot individual scores
        scores = [r.get("primary_score", 0) for r in results]
        iterations = list(range(1, len(scores) + 1))

        ax.plot(iterations, scores, "o-", linewidth=2, markersize=8, label="Score")

        # Plot running best
        running_best = []
        current_best = 0
        for s in scores:
            current_best = max(current_best, s)
            running_best.append(current_best)

        ax.plot(iterations, running_best, "--", linewidth=2, alpha=0.7, label="Best so far")

        ax.set_xlabel("Experiment #")
        ax.set_ylabel("Score")
        ax.set_title("Learning Curve")
        ax.legend()

        plt.tight_layout()

        if save:
            path = self.output_dir / "learning_curve.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.debug(f"Learning curve saved to {path}")
            return path

        return None

    def generate_all_plots(
        self,
        best_result: EvaluationResult,
        all_results: list[dict[str, Any]],
        class_names: list[str] | None = None,
    ) -> dict[str, Path]:
        """
        Generate all plots for the best model and overall results.

        Args:
            best_result: Best evaluation result.
            all_results: All result dictionaries.
            class_names: Optional class labels.

        Returns:
            Dictionary mapping plot names to paths.
        """
        plots = {}

        # Best model plots
        cm_path = self.plot_confusion_matrix(best_result, class_names)
        if cm_path:
            plots["confusion_matrix"] = cm_path

        roc_path = self.plot_roc_curve(best_result)
        if roc_path:
            plots["roc_curve"] = roc_path

        pr_path = self.plot_pr_curve(best_result)
        if pr_path:
            plots["pr_curve"] = pr_path

        fi_path = self.plot_feature_importance(best_result)
        if fi_path:
            plots["feature_importance"] = fi_path

        # Overall plots
        lb_path = self.plot_leaderboard(all_results)
        if lb_path:
            plots["leaderboard"] = lb_path

        lc_path = self.plot_learning_curve(all_results)
        if lc_path:
            plots["learning_curve"] = lc_path

        logger.info(f"Generated {len(plots)} plots")
        return plots
