"""Command-line interface for IteraML."""

from pathlib import Path

import click

from iteraml import __version__
from iteraml.config import (
    DEFAULT_BUDGET_MINUTES,
    DEFAULT_BUDGET_RUNS,
    DEFAULT_CV_FOLDS,
    DEFAULT_PRIMARY_METRIC,
    DEFAULT_RANDOM_SEED,
    SUPPORTED_METRICS,
    RunConfig,
)


@click.group()
@click.version_option(version=__version__, prog_name="iteraml")
def main():
    """IteraML: LLM-augmented supervised classification pipeline.

    Run automated ML experiments with intelligent recipe proposals.
    """
    pass


@main.command()
@click.option(
    "--data",
    "-d",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to dataset file (CSV or Parquet).",
)
@click.option(
    "--target",
    "-t",
    required=True,
    type=str,
    help="Name of the target column.",
)
@click.option(
    "--primary-metric",
    "-m",
    type=click.Choice(SUPPORTED_METRICS),
    default=DEFAULT_PRIMARY_METRIC,
    show_default=True,
    help="Primary metric to optimize.",
)
@click.option(
    "--budget-runs",
    "-r",
    type=int,
    default=DEFAULT_BUDGET_RUNS,
    show_default=True,
    help="Maximum number of experiments to run.",
)
@click.option(
    "--budget-minutes",
    type=int,
    default=DEFAULT_BUDGET_MINUTES,
    show_default=True,
    help="Maximum runtime in minutes.",
)
@click.option(
    "--seed",
    type=int,
    default=DEFAULT_RANDOM_SEED,
    show_default=True,
    help="Random seed for reproducibility.",
)
@click.option(
    "--cv-folds",
    type=int,
    default=DEFAULT_CV_FOLDS,
    show_default=True,
    help="Number of cross-validation folds.",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("out"),
    show_default=True,
    help="Output directory for results.",
)
@click.option(
    "--openai-model",
    type=str,
    default="gpt-4o",
    show_default=True,
    help="OpenAI model for LLM advisor.",
)
@click.option(
    "--no-llm",
    is_flag=True,
    default=False,
    help="Disable LLM advisor (use only baseline experiments).",
)
def run(
    data: Path,
    target: str,
    primary_metric: str,
    budget_runs: int,
    budget_minutes: int,
    seed: int,
    cv_folds: int,
    output_dir: Path,
    openai_model: str,
    no_llm: bool,
):
    """Run the ML pipeline on a dataset.

    Example:
        iteraml run --data data.csv --target label --primary-metric f1

    This will:
    1. Load and profile your dataset
    2. Run baseline experiments
    3. Use LLM to propose improvements
    4. Generate a final report with the best model
    """
    from iteraml.orchestrator import Orchestrator

    click.echo("=" * 60)
    click.echo("  IteraML - LLM-Augmented Classification Pipeline")
    click.echo("=" * 60)
    click.echo()

    # Create config
    config = RunConfig(
        data_path=data,
        target_column=target,
        primary_metric=primary_metric,
        budget_runs=budget_runs,
        budget_minutes=budget_minutes,
        seed=seed,
        cv_folds=cv_folds,
        output_dir=output_dir,
        openai_model=openai_model if not no_llm else "",
    )

    click.echo(f"Dataset: {data}")
    click.echo(f"Target: {target}")
    click.echo(f"Metric: {primary_metric}")
    click.echo(f"Budget: {budget_runs} runs / {budget_minutes} minutes")
    click.echo(f"Output: {output_dir}")
    click.echo()

    try:
        orchestrator = Orchestrator(config)
        summary = orchestrator.run()

        click.echo()
        click.echo("=" * 60)
        click.echo("  Results")
        click.echo("=" * 60)
        click.echo(f"  Best model: {summary.get('best_model', 'N/A')}")
        click.echo(f"  Best score: {summary.get('best_score', 0):.4f}")
        click.echo(f"  Total runs: {summary.get('total_runs', 0)}")
        click.echo(f"  Total time: {summary.get('total_time_sec', 0) / 60:.1f} minutes")
        click.echo()
        click.echo(f"  Report: {output_dir / 'report.md'}")
        click.echo(f"  Model:  {output_dir / 'best_model.pkl'}")
        click.echo("=" * 60)

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.option(
    "--data",
    "-d",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to dataset file.",
)
@click.option(
    "--target",
    "-t",
    required=True,
    type=str,
    help="Name of the target column.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("profile.json"),
    help="Output path for profile.",
)
def profile(data: Path, target: str, output: Path):
    """Profile a dataset without running experiments.

    Generates a JSON file with:
    - Dataset statistics
    - Column analysis
    - Leakage checks
    - Split recommendations
    """
    from iteraml.data.loader import DatasetLoader
    from iteraml.data.profiler import DataProfiler

    click.echo(f"Profiling {data}...")

    try:
        loader = DatasetLoader(data, target).load()
        profiler = DataProfiler(loader)
        profile_data = profiler.profile()
        profiler.save(output)

        click.echo(f"Profile saved to {output}")
        click.echo()
        click.echo("Summary:")
        click.echo(f"  Rows: {profile_data['dataset']['n_rows']:,}")
        click.echo(f"  Features: {profile_data['dataset']['n_cols']}")
        click.echo(f"  Task: {profile_data['dataset']['task']}")
        click.echo(f"  Imbalance ratio: {profile_data['target']['imbalance_ratio']}")

        if profile_data.get("warnings"):
            click.echo()
            click.echo("Warnings:")
            for w in profile_data["warnings"]:
                click.echo(f"  - {w}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument("model_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--data",
    "-d",
    type=click.Path(exists=True, path_type=Path),
    help="Data to predict on (optional).",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output path for predictions.",
)
def predict(model_path: Path, data: Path | None, output: Path | None):
    """Load a saved model and make predictions.

    Example:
        iteraml predict out/best_model.pkl --data test.csv --output predictions.csv
    """
    import pickle

    import pandas as pd

    click.echo(f"Loading model from {model_path}...")

    try:
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)

        click.echo("Model loaded successfully.")

        if data is not None:
            df = pd.read_csv(data)
            click.echo(f"Making predictions on {len(df)} rows...")

            predictions = pipeline.predict(df)

            if output:
                result_df = pd.DataFrame({"prediction": predictions})
                result_df.to_csv(output, index=False)
                click.echo(f"Predictions saved to {output}")
            else:
                click.echo("Predictions:")
                for i, pred in enumerate(predictions[:10]):
                    click.echo(f"  {i}: {pred}")
                if len(predictions) > 10:
                    click.echo(f"  ... and {len(predictions) - 10} more")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@main.command()
@click.argument("output_dir", type=click.Path(exists=True, path_type=Path))
def leaderboard(output_dir: Path):
    """Show the experiment leaderboard.

    Example:
        iteraml leaderboard out/
    """
    from iteraml.runner.artifacts import ArtifactManager

    try:
        manager = ArtifactManager(output_dir)
        df = manager.get_leaderboard()

        if df.empty:
            click.echo("No results found.")
            return

        click.echo()
        click.echo("Experiment Leaderboard")
        click.echo("=" * 70)
        click.echo(df.to_string(index=False))
        click.echo("=" * 70)

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


if __name__ == "__main__":
    main()
