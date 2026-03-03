"""Main pipeline orchestrator for IteraML."""

import time
from pathlib import Path
from typing import Any

import pandas as pd

from iteraml.config import (
    MAX_ITERATIONS_WITHOUT_IMPROVEMENT,
    MIN_ITERATIONS,
    PLATEAU_TOLERANCE,
    RunConfig,
)
from iteraml.data.loader import DatasetLoader
from iteraml.data.profiler import DataProfiler
from iteraml.data.split import SplitManager
from iteraml.llm.advisor import LLMAdvisor
from iteraml.recipes.library import ModelLibrary
from iteraml.recipes.schema import Recipe
from iteraml.recipes.validator import RecipeValidator
from iteraml.reporting.plots import PlotGenerator
from iteraml.reporting.report import ReportGenerator
from iteraml.runner.artifacts import ArtifactManager
from iteraml.runner.evaluator import EvaluationResult, Evaluator
from iteraml.runner.pipeline_builder import PipelineBuilder
from iteraml.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


class Orchestrator:
    """Main orchestrator for the ML pipeline."""

    def __init__(self, config: RunConfig):
        """
        Initialize the orchestrator.

        Args:
            config: Run configuration.
        """
        self.config = config

        # Set up logging
        setup_logging(log_file=config.output_dir / "run.log")

        # Initialize components
        self.artifact_manager = ArtifactManager(config.output_dir)
        self.plot_generator = PlotGenerator(config.output_dir / "plots")
        self.report_generator = ReportGenerator(config.output_dir)

        # Will be initialized during run
        self.loader: DatasetLoader | None = None
        self.profiler: DataProfiler | None = None
        self.profile: dict[str, Any] | None = None
        self.split_manager: SplitManager | None = None
        self.pipeline_builder: PipelineBuilder | None = None
        self.evaluator: Evaluator | None = None
        self.validator: RecipeValidator | None = None
        self.advisor: LLMAdvisor | None = None

        # State tracking
        self._results: list[EvaluationResult] = []
        self._best_result: EvaluationResult | None = None
        self._best_score: float = float("-inf")
        self._iterations_without_improvement = 0
        self._start_time: float = 0.0
        self._run_count = 0

        # Initialize optional models
        ModelLibrary.initialize_optional_models()

    def run(self) -> dict[str, Any]:
        """
        Run the complete ML pipeline.

        Returns:
            Summary dictionary with results.
        """
        logger.info("=" * 60)
        logger.info("Starting IteraML Pipeline")
        logger.info("=" * 60)

        self._start_time = time.time()

        try:
            # Phase 1: Load and profile data
            self._load_data()
            self._profile_data()

            # Phase 2: Set up components
            self._setup_components()

            # Phase 3: Run baseline experiments
            self._run_baselines()

            # Phase 4: Iterative improvement loop
            self._run_improvement_loop()

            # Phase 5: Generate final outputs
            return self._finalize()

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

    def _load_data(self) -> None:
        """Load the dataset."""
        logger.info(f"Loading data from {self.config.data_path}")

        self.loader = DatasetLoader(
            data_path=self.config.data_path,
            target_column=self.config.target_column,
            seed=self.config.seed,
        )
        self.loader.load()

        logger.info(f"Loaded {len(self.loader.df)} rows, {len(self.loader.X.columns)} features")

    def _profile_data(self) -> None:
        """Profile the dataset."""
        logger.info("Profiling dataset...")

        self.profiler = DataProfiler(self.loader)
        self.profile = self.profiler.profile()

        # Save profile
        self.artifact_manager.save_profile(self.profile)

        # Log warnings
        for warning in self.profile.get("warnings", []):
            logger.warning(f"Profile warning: {warning}")

    def _setup_components(self) -> None:
        """Initialize pipeline components."""
        logger.info("Setting up components...")

        # Split manager from profile recommendation
        self.split_manager = SplitManager.from_profile(
            self.profile,
            n_folds=self.config.cv_folds,
            seed=self.config.seed,
        )

        # Pipeline builder
        self.pipeline_builder = PipelineBuilder.from_loader(
            self.loader,
            random_state=self.config.seed,
        )

        # Evaluator
        self.evaluator = Evaluator(
            X=self.loader.X,
            y=self.loader.y,
            split_manager=self.split_manager,
            primary_metric=self.config.primary_metric,
        )

        # Validator
        self.validator = RecipeValidator(profile=self.profile)

        # LLM Advisor
        self.advisor = LLMAdvisor(
            model=self.config.openai_model,
            profile=self.profile,
        )

    def _run_baselines(self) -> None:
        """Run baseline experiments."""
        logger.info("Running baseline experiments...")

        baselines = Recipe.get_baselines(self.config.primary_metric)

        for recipe in baselines:
            if self._should_stop():
                break

            self._run_experiment(recipe)

    def _run_improvement_loop(self) -> None:
        """Run the iterative improvement loop."""
        logger.info("Starting improvement loop...")

        while not self._should_stop():
            # Get LLM proposals
            recipes = self._get_llm_proposals()

            if not recipes:
                logger.info("No more recipes to try")
                break

            # Run proposed experiments
            for recipe in recipes:
                if self._should_stop():
                    break

                self._run_experiment(recipe)

    def _run_experiment(self, recipe: Recipe) -> EvaluationResult | None:
        """
        Run a single experiment.

        Args:
            recipe: Recipe to run.

        Returns:
            Evaluation result or None if failed.
        """
        self._run_count += 1
        logger.info(f"\n--- Experiment {self._run_count}: {recipe.name or recipe.recipe_id} ---")

        try:
            # Build pipeline
            pipeline = self.pipeline_builder.build(recipe)

            # Evaluate
            result = self.evaluator.evaluate(pipeline, recipe)

            # Store result
            self._results.append(result)
            self.artifact_manager.save_result(result, recipe.to_dict())

            # Update best
            self._update_best(result, pipeline, recipe)

            return result

        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            return None

    def _update_best(
        self,
        result: EvaluationResult,
        pipeline: Any,
        recipe: Recipe,
    ) -> None:
        """Update best model tracking."""
        score = result.primary_score

        # Check for improvement
        if score > self._best_score + PLATEAU_TOLERANCE:
            improvement = score - self._best_score
            logger.info(f"🎉 New best! Score improved by {improvement:.4f}")

            self._best_score = score
            self._best_result = result
            self._iterations_without_improvement = 0

            # Save as best model
            # Retrain on full data for final model
            try:
                pipeline.fit(self.loader.X, self.loader.y)
                self.artifact_manager.save_model(pipeline, recipe.recipe_id, is_best=True)
            except Exception as e:
                logger.warning(f"Could not save best model: {e}")

        else:
            self._iterations_without_improvement += 1

    def _get_llm_proposals(self) -> list[Recipe]:
        """Get recipe proposals from LLM."""
        if not self.advisor.is_available():
            logger.info("LLM not available, using fallback recipes")
            return self.advisor._get_fallback_recipes(self.config.primary_metric)

        # Prepare inputs
        profile_summary = self.profiler.get_summary_for_llm()
        previous_results = [r.to_dict() for r in self._results]
        remaining_runs = self.config.budget_runs - self._run_count

        # Get proposals
        recipes, analysis = self.advisor.propose_recipes(
            profile_summary=profile_summary,
            previous_results=previous_results,
            remaining_runs=remaining_runs,
            primary_metric=self.config.primary_metric,
        )

        if analysis:
            logger.info(f"LLM analysis: {analysis[:200]}...")

        # Validate and deduplicate
        valid_recipes = []
        tried_ids = {r.recipe_id for r in self._results}

        for recipe in recipes:
            # Skip if already tried
            if recipe.recipe_id in tried_ids:
                logger.debug(f"Skipping duplicate recipe: {recipe.recipe_id}")
                continue

            # Validate
            is_valid, errors = self.validator.validate(recipe)
            if is_valid:
                valid_recipes.append(recipe)
            else:
                logger.warning(f"Invalid recipe {recipe.recipe_id}: {errors}")

        return valid_recipes

    def _should_stop(self) -> bool:
        """Check stopping conditions."""
        # Budget exhausted
        if self._run_count >= self.config.budget_runs:
            logger.info("Stopping: budget exhausted")
            return True

        # Time limit
        elapsed_minutes = (time.time() - self._start_time) / 60
        if elapsed_minutes >= self.config.budget_minutes:
            logger.info("Stopping: time limit reached")
            return True

        # Plateau detection (after minimum iterations)
        if self._run_count >= MIN_ITERATIONS:
            if self._iterations_without_improvement >= MAX_ITERATIONS_WITHOUT_IMPROVEMENT:
                logger.info("Stopping: score plateau detected")
                return True

        return False

    def _finalize(self) -> dict[str, Any]:
        """Generate final outputs and return summary."""
        logger.info("\n" + "=" * 60)
        logger.info("Finalizing results...")
        logger.info("=" * 60)

        total_time = time.time() - self._start_time

        # Save leaderboard
        self.artifact_manager.save_leaderboard()

        # Get best result
        best_dict = self.artifact_manager.get_best_result()

        # Generate plots
        plots = {}
        if self._best_result is not None:
            try:
                all_results = self.artifact_manager.load_results()
                plots = self.plot_generator.generate_all_plots(
                    best_result=self._best_result,
                    all_results=all_results,
                    class_names=[str(c) for c in self.evaluator.classes_],
                )
            except Exception as e:
                logger.warning(f"Plot generation failed: {e}")

        # Generate analysis
        analysis = ""
        if self.advisor.is_available():
            try:
                all_results = self.artifact_manager.load_results()
                analysis = self.advisor.analyze_results(
                    profile_summary=self.profiler.get_summary_for_llm(),
                    all_results=all_results,
                    best_model=best_dict,
                )
            except Exception as e:
                logger.warning(f"Analysis generation failed: {e}")

        # Generate report
        metadata = {
            "data_path": str(self.config.data_path),
            "target_column": self.config.target_column,
            "primary_metric": self.config.primary_metric,
            "seed": self.config.seed,
            "total_time_sec": total_time,
            "total_runs": self._run_count,
        }

        self.report_generator.generate(
            profile=self.profile,
            results=self.artifact_manager.load_results(),
            best_result=best_dict,
            analysis=analysis,
            plots=plots,
            metadata=metadata,
        )

        # Save metadata
        self.artifact_manager.save_metadata(metadata)

        # Summary
        summary = self.artifact_manager.get_run_summary()
        summary["total_time_sec"] = total_time

        logger.info(f"\nPipeline complete!")
        logger.info(f"  Total experiments: {summary['total_runs']}")
        logger.info(f"  Best score: {summary['best_score']:.4f}")
        logger.info(f"  Best model: {summary['best_model']}")
        logger.info(f"  Total time: {total_time / 60:.1f} minutes")
        logger.info(f"\nOutputs saved to: {self.config.output_dir}")

        return summary


def run_pipeline(
    data_path: str | Path,
    target_column: str,
    primary_metric: str = "f1",
    budget_runs: int = 25,
    budget_minutes: int = 30,
    seed: int = 42,
    output_dir: str | Path = "out",
    openai_model: str = "gpt-4o",
) -> dict[str, Any]:
    """
    Convenience function to run the IteraML pipeline.

    Args:
        data_path: Path to dataset file.
        target_column: Name of target column.
        primary_metric: Primary metric to optimize.
        budget_runs: Maximum number of experiments.
        budget_minutes: Maximum runtime in minutes.
        seed: Random seed.
        output_dir: Output directory.
        openai_model: OpenAI model to use.

    Returns:
        Summary dictionary.
    """
    config = RunConfig(
        data_path=Path(data_path),
        target_column=target_column,
        primary_metric=primary_metric,
        budget_runs=budget_runs,
        budget_minutes=budget_minutes,
        seed=seed,
        output_dir=Path(output_dir),
        openai_model=openai_model,
    )

    orchestrator = Orchestrator(config)
    return orchestrator.run()
