"""Report generation for experiment results."""

from datetime import datetime
from pathlib import Path
from typing import Any

from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """Generate markdown reports for experiment results."""

    def __init__(self, output_dir: Path | str):
        """
        Initialize the report generator.

        Args:
            output_dir: Directory to save reports.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        profile: dict[str, Any],
        results: list[dict[str, Any]],
        best_result: dict[str, Any] | None,
        analysis: str,
        plots: dict[str, Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """
        Generate a comprehensive markdown report.

        Args:
            profile: Data profile dictionary.
            results: List of all result dictionaries.
            best_result: Best result dictionary.
            analysis: LLM-generated analysis text.
            plots: Dictionary of plot paths.
            metadata: Run metadata.

        Returns:
            Path to generated report.
        """
        sections = []

        # Header
        sections.append(self._generate_header(metadata))

        # Dataset Summary
        sections.append(self._generate_dataset_summary(profile))

        # Iteration History
        sections.append(self._generate_iteration_history(results))

        # Best Model
        sections.append(self._generate_best_model_section(best_result))

        # Plots
        if plots:
            sections.append(self._generate_plots_section(plots))

        # Analysis
        sections.append(self._generate_analysis_section(analysis))

        # Recommendations
        sections.append(self._generate_recommendations(profile, results, best_result))

        # Footer
        sections.append(self._generate_footer(metadata))

        # Combine and save
        content = "\n\n".join(sections)
        report_path = self.output_dir / "report.md"

        with open(report_path, "w") as f:
            f.write(content)

        logger.info(f"Report saved to {report_path}")
        return report_path

    def _generate_header(self, metadata: dict[str, Any] | None) -> str:
        """Generate report header."""
        lines = [
            "# IteraML Experiment Report",
            "",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ]

        if metadata:
            if "data_path" in metadata:
                lines.append(f"Dataset: `{metadata['data_path']}`")
            if "primary_metric" in metadata:
                lines.append(f"Primary Metric: {metadata['primary_metric']}")
            if "seed" in metadata:
                lines.append(f"Random Seed: {metadata['seed']}")

        return "\n".join(lines)

    def _generate_dataset_summary(self, profile: dict[str, Any]) -> str:
        """Generate dataset summary section."""
        lines = ["## Dataset Summary", ""]

        dataset = profile.get("dataset", {})
        target = profile.get("target", {})

        lines.extend([
            f"- **Rows**: {dataset.get('n_rows', 'N/A'):,}",
            f"- **Features**: {dataset.get('n_cols', 'N/A')}",
            f"- **Task**: {dataset.get('task', 'N/A')} classification",
            f"- **Classes**: {dataset.get('n_classes', 'N/A')}",
            "",
            "### Target Distribution",
            "",
        ])

        class_counts = target.get("class_counts", {})
        total = sum(class_counts.values()) if class_counts else 1

        for cls, count in class_counts.items():
            pct = count / total * 100 if total > 0 else 0
            lines.append(f"- {cls}: {count:,} ({pct:.1f}%)")

        if target.get("is_severely_imbalanced"):
            lines.extend([
                "",
                f"⚠️ **Severe class imbalance detected** (ratio: {target.get('imbalance_ratio', 'N/A')})",
            ])

        # Warnings
        warnings = profile.get("warnings", [])
        if warnings:
            lines.extend(["", "### Warnings", ""])
            for w in warnings:
                lines.append(f"- ⚠️ {w}")

        return "\n".join(lines)

    def _generate_iteration_history(self, results: list[dict[str, Any]]) -> str:
        """Generate iteration history table."""
        lines = ["## Experiment History", ""]

        if not results:
            lines.append("No experiments run yet.")
            return "\n".join(lines)

        # Sort by score (descending)
        sorted_results = sorted(
            results, key=lambda x: x.get("primary_score", 0), reverse=True
        )

        # Table header
        lines.extend([
            "| Rank | Model | Recipe ID | Score | Std | Time (s) |",
            "|------|-------|-----------|-------|-----|----------|",
        ])

        for i, r in enumerate(sorted_results, 1):
            model = r.get("model_family", "?")[:15]
            recipe_id = r.get("recipe_id", "?")[:20]
            score = r.get("primary_score", 0)
            std = r.get("primary_score_std", 0)
            time_sec = r.get("training_time_sec", 0)

            lines.append(
                f"| {i} | {model} | {recipe_id} | {score:.4f} | ±{std:.4f} | {time_sec:.1f} |"
            )

        return "\n".join(lines)

    def _generate_best_model_section(self, best_result: dict[str, Any] | None) -> str:
        """Generate best model section."""
        lines = ["## Best Model", ""]

        if not best_result:
            lines.append("No model selected yet.")
            return "\n".join(lines)

        lines.extend([
            f"**Model Family**: {best_result.get('model_family', 'N/A')}",
            "",
            f"**Recipe ID**: `{best_result.get('recipe_id', 'N/A')}`",
            "",
            f"**Primary Score**: {best_result.get('primary_score', 0):.4f} "
            f"(±{best_result.get('primary_score_std', 0):.4f})",
            "",
        ])

        # All metrics
        metrics = best_result.get("metrics", {})
        if metrics:
            lines.extend(["### Metrics", ""])
            for metric, value in metrics.items():
                lines.append(f"- {metric}: {value:.4f}")

        # Recipe details
        recipe = best_result.get("recipe", {})
        if recipe:
            lines.extend(["", "### Configuration", ""])

            preprocessing = recipe.get("preprocessing", {})
            if preprocessing:
                lines.append("**Preprocessing:**")
                for k, v in preprocessing.items():
                    if v and v != "none":
                        lines.append(f"  - {k}: {v}")

            model = recipe.get("model", {})
            if model:
                lines.extend(["", "**Model:**"])
                lines.append(f"  - family: {model.get('family', 'N/A')}")
                params = model.get("params", {})
                for k, v in params.items():
                    lines.append(f"  - {k}: {v}")

        return "\n".join(lines)

    def _generate_plots_section(self, plots: dict[str, Path]) -> str:
        """Generate plots section."""
        lines = ["## Visualizations", ""]

        for name, path in plots.items():
            # Use relative path for markdown
            rel_path = path.name
            display_name = name.replace("_", " ").title()
            lines.append(f"### {display_name}")
            lines.append("")
            lines.append(f"![{display_name}](plots/{rel_path})")
            lines.append("")

        return "\n".join(lines)

    def _generate_analysis_section(self, analysis: str) -> str:
        """Generate analysis section."""
        lines = ["## Analysis", ""]

        if analysis:
            lines.append(analysis)
        else:
            lines.append("No analysis available.")

        return "\n".join(lines)

    def _generate_recommendations(
        self,
        profile: dict[str, Any],
        results: list[dict[str, Any]],
        best_result: dict[str, Any] | None,
    ) -> str:
        """Generate recommendations section."""
        lines = ["## Recommendations", ""]

        recommendations = []

        # Based on results
        if results:
            scores = [r.get("primary_score", 0) for r in results]
            best_score = max(scores)

            if best_score < 0.6:
                recommendations.append(
                    "Consider feature engineering or collecting more data - "
                    "model performance is relatively low."
                )

            if best_score > 0.95:
                recommendations.append(
                    "Very high performance achieved. Verify there's no data leakage "
                    "and test on truly held-out data."
                )

            # Check variance
            stds = [r.get("primary_score_std", 0) for r in results]
            if max(stds) > 0.05:
                recommendations.append(
                    "High variance observed in some models. Consider more robust "
                    "cross-validation or ensemble methods."
                )

        # Based on profile
        if profile.get("target", {}).get("is_severely_imbalanced"):
            recommendations.append(
                "Given the class imbalance, consider using PR-AUC as the primary metric "
                "and threshold tuning for deployment."
            )

        # Based on best model
        if best_result:
            model = best_result.get("model_family", "")
            if model in ["logistic_regression", "naive_bayes"]:
                recommendations.append(
                    "A simple model performed best. This suggests the relationship "
                    "may be approximately linear - consider feature interactions."
                )
            elif model in ["random_forest", "gradient_boosting"]:
                recommendations.append(
                    "Tree-based ensemble performed best. For deployment, consider "
                    "model compression or using SHAP for interpretability."
                )

        if not recommendations:
            recommendations.append(
                "Continue experimentation with different preprocessing strategies "
                "and model hyperparameters."
            )

        for rec in recommendations:
            lines.append(f"- {rec}")

        # Next steps
        lines.extend([
            "",
            "### Next Steps",
            "",
            "1. Evaluate the best model on a truly held-out test set",
            "2. Consider model calibration if probability outputs are important",
            "3. Document the final model and preprocessing pipeline",
            "4. Set up monitoring for model performance in production",
        ])

        return "\n".join(lines)

    def _generate_footer(self, metadata: dict[str, Any] | None) -> str:
        """Generate report footer."""
        lines = [
            "---",
            "",
            "*Report generated by [IteraML](https://github.com/iteraml)*",
        ]

        if metadata:
            if "total_time_sec" in metadata:
                minutes = metadata["total_time_sec"] / 60
                lines.append(f"Total runtime: {minutes:.1f} minutes")

        return "\n".join(lines)
