"""Artifact management for experiment results."""

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from iteraml.runner.evaluator import EvaluationResult
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class ArtifactManager:
    """Manage experiment artifacts (models, results, metadata)."""

    def __init__(self, output_dir: Path | str):
        """
        Initialize the artifact manager.

        Args:
            output_dir: Base output directory.
        """
        self.output_dir = Path(output_dir)
        self.runs_dir = self.output_dir / "runs"
        self.plots_dir = self.output_dir / "plots"

        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(exist_ok=True)
        self.plots_dir.mkdir(exist_ok=True)

        # Results file
        self.results_file = self.output_dir / "results.jsonl"
        self.leaderboard_file = self.output_dir / "leaderboard.csv"

        logger.info(f"Artifact manager initialized at {self.output_dir}")

    def save_profile(self, profile: dict[str, Any]) -> Path:
        """
        Save data profile.

        Args:
            profile: Profile dictionary.

        Returns:
            Path to saved file.
        """
        path = self.output_dir / "profile.json"
        with open(path, "w") as f:
            json.dump(profile, f, indent=2, default=str)
        logger.info(f"Profile saved to {path}")
        return path

    def save_result(self, result: EvaluationResult, recipe_dict: dict[str, Any]) -> Path:
        """
        Save evaluation result to results.jsonl.

        Args:
            result: Evaluation result.
            recipe_dict: Recipe configuration.

        Returns:
            Path to results file.
        """
        # Create result entry
        entry = {
            "timestamp": datetime.now().isoformat(),
            "run_id": f"{result.recipe_id}_{datetime.now().strftime('%H%M%S')}",
            **result.to_dict(),
            "recipe": recipe_dict,
        }

        # Append to results file
        with open(self.results_file, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

        logger.debug(f"Result appended to {self.results_file}")
        return self.results_file

    def save_model(
        self,
        pipeline: Pipeline,
        recipe_id: str,
        is_best: bool = False,
    ) -> Path:
        """
        Save a trained model pipeline.

        Args:
            pipeline: Trained sklearn Pipeline.
            recipe_id: Recipe identifier.
            is_best: If True, also save as best_model.pkl.

        Returns:
            Path to saved model.
        """
        # Save to runs directory
        model_path = self.runs_dir / f"{recipe_id}_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
        logger.debug(f"Model saved to {model_path}")

        # Save as best model if specified
        if is_best:
            best_path = self.output_dir / "best_model.pkl"
            with open(best_path, "wb") as f:
                pickle.dump(pipeline, f)
            logger.info(f"Best model saved to {best_path}")

        return model_path

    def load_model(self, path: Path | str) -> Pipeline:
        """
        Load a saved model.

        Args:
            path: Path to model file.

        Returns:
            Loaded Pipeline.
        """
        with open(path, "rb") as f:
            return pickle.load(f)

    def load_results(self) -> list[dict[str, Any]]:
        """
        Load all results from results.jsonl.

        Returns:
            List of result dictionaries.
        """
        if not self.results_file.exists():
            return []

        results = []
        with open(self.results_file) as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))

        return results

    def get_leaderboard(self, metric: str = "primary_score") -> pd.DataFrame:
        """
        Generate leaderboard from results.

        Args:
            metric: Metric to sort by.

        Returns:
            DataFrame with leaderboard.
        """
        results = self.load_results()

        if not results:
            return pd.DataFrame()

        rows = []
        for r in results:
            rows.append({
                "rank": 0,  # Will be set after sorting
                "recipe_id": r.get("recipe_id", ""),
                "model": r.get("model_family", ""),
                "metric": r.get("primary_metric", ""),
                "score": r.get("primary_score", 0.0),
                "score_std": r.get("primary_score_std", 0.0),
                "time_sec": r.get("training_time_sec", 0.0),
                "timestamp": r.get("timestamp", ""),
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("score", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1

        return df[["rank", "recipe_id", "model", "metric", "score", "score_std", "time_sec"]]

    def save_leaderboard(self) -> Path:
        """
        Save leaderboard to CSV.

        Returns:
            Path to leaderboard file.
        """
        df = self.get_leaderboard()
        df.to_csv(self.leaderboard_file, index=False)
        logger.info(f"Leaderboard saved to {self.leaderboard_file}")
        return self.leaderboard_file

    def get_best_result(self) -> dict[str, Any] | None:
        """
        Get the best result based on primary score.

        Returns:
            Best result dictionary or None.
        """
        results = self.load_results()

        if not results:
            return None

        # Sort by primary_score (descending for most metrics)
        # Note: log_loss should be minimized, but we store results with maximize=False handled
        best = max(results, key=lambda r: r.get("primary_score", 0.0))
        return best

    def get_top_results(self, n: int = 5) -> list[dict[str, Any]]:
        """
        Get top N results.

        Args:
            n: Number of results to return.

        Returns:
            List of top result dictionaries.
        """
        results = self.load_results()
        sorted_results = sorted(
            results, key=lambda r: r.get("primary_score", 0.0), reverse=True
        )
        return sorted_results[:n]

    def save_metadata(self, metadata: dict[str, Any]) -> Path:
        """
        Save run metadata.

        Args:
            metadata: Metadata dictionary.

        Returns:
            Path to metadata file.
        """
        path = self.output_dir / "metadata.json"
        with open(path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        logger.debug(f"Metadata saved to {path}")
        return path

    def get_run_summary(self) -> dict[str, Any]:
        """
        Get summary of all runs.

        Returns:
            Summary dictionary.
        """
        results = self.load_results()
        best = self.get_best_result()

        if not results:
            return {
                "total_runs": 0,
                "best_score": None,
                "best_model": None,
            }

        scores = [r.get("primary_score", 0.0) for r in results]
        times = [r.get("training_time_sec", 0.0) for r in results]

        return {
            "total_runs": len(results),
            "best_score": best.get("primary_score") if best else None,
            "best_model": best.get("model_family") if best else None,
            "best_recipe_id": best.get("recipe_id") if best else None,
            "avg_score": sum(scores) / len(scores),
            "total_time_sec": sum(times),
            "models_tried": list(set(r.get("model_family", "") for r in results)),
        }

    def cleanup_old_runs(self, keep_best: int = 5) -> int:
        """
        Remove old model files, keeping only the top performers.

        Args:
            keep_best: Number of best models to keep.

        Returns:
            Number of files removed.
        """
        top_results = self.get_top_results(keep_best)
        keep_ids = {r.get("recipe_id") for r in top_results}

        removed = 0
        for model_file in self.runs_dir.glob("*_model.pkl"):
            recipe_id = model_file.stem.replace("_model", "")
            if recipe_id not in keep_ids:
                model_file.unlink()
                removed += 1

        if removed > 0:
            logger.info(f"Cleaned up {removed} old model files")

        return removed
