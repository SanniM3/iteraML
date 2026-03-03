"""Prompt templates for LLM advisor."""

import json

from iteraml.recipes.schema import RECIPE_SCHEMA_FOR_LLM


SYSTEM_PROMPT = """You are an expert ML experiment planner for tabular classification tasks. Your role is to propose experiment recipes that will improve model performance.

IMPORTANT RULES:
1. Output ONLY valid JSON that matches the provided schema
2. Do NOT include any code or executable content
3. Propose 1-3 recipes per request, focusing on the most promising improvements
4. Each recipe should have a clear rationale explaining why it might improve performance
5. Consider the dataset profile and previous results when making recommendations
6. Avoid proposing duplicate or very similar recipes to ones already tried
7. Be conservative with hyperparameters - stay within the provided bounds

When proposing recipes, consider:
- Data characteristics (missing values, imbalance, high cardinality)
- Previous experiment results (what worked, what didn't)
- Model complexity vs. dataset size
- Potential for overfitting

Your response must be a JSON object with this structure:
{
  "recipes": [...],
  "analysis": "Brief explanation of your reasoning"
}"""


RECIPE_GENERATION_PROMPT = """## Task
Propose 1-3 experiment recipes to improve classification performance.

## Dataset Profile
{profile_summary}

## Previous Results (sorted by score, best first)
{previous_results}

## Constraints
- Remaining budget: {remaining_runs} runs
- Allowed models: {allowed_models}
- Primary metric: {primary_metric}

## Recipe Schema
{recipe_schema}

## Focus Area
{focus_area}

## Response Format
Return a JSON object with:
1. "recipes": array of 1-3 recipe objects matching the schema above
2. "analysis": string explaining your reasoning (2-3 sentences)

Each recipe must include:
- recipe_id: unique identifier (e.g., "xgb_balanced_v1")
- name: descriptive name
- explanation: why this might improve performance
- preprocessing: configuration object
- model: family and params within bounds
- evaluation: cv_folds and split_type

RESPOND ONLY WITH THE JSON OBJECT, NO ADDITIONAL TEXT."""


ANALYSIS_PROMPT = """## Task
Analyze the experiment results and provide insights.

## Dataset Profile
{profile_summary}

## All Results
{all_results}

## Best Model
{best_model}

## Questions to Answer
1. What worked well and why?
2. What didn't work and why?
3. What are the key factors driving model performance?
4. Are there any concerns (overfitting, data leakage, etc.)?
5. What would you recommend for next steps?

Provide a concise analysis (3-5 paragraphs) suitable for a technical report."""


def format_recipe_generation_prompt(
    profile_summary: str,
    previous_results: list[dict],
    remaining_runs: int,
    primary_metric: str,
    focus_area: str = "general improvement",
    allowed_models: list[str] | None = None,
) -> str:
    """
    Format the recipe generation prompt.

    Args:
        profile_summary: Text summary of data profile.
        previous_results: List of previous result dictionaries.
        remaining_runs: Remaining experiment budget.
        primary_metric: Primary metric to optimize.
        focus_area: Specific area to focus on.
        allowed_models: List of allowed model families.

    Returns:
        Formatted prompt string.
    """
    # Format previous results
    if previous_results:
        results_text = ""
        for i, r in enumerate(previous_results[:10], 1):
            results_text += (
                f"{i}. {r.get('model_family', 'unknown')} ({r.get('recipe_id', '')}): "
                f"{r.get('primary_metric', 'metric')}={r.get('primary_score', 0):.4f} "
                f"(±{r.get('primary_score_std', 0):.4f})\n"
            )
            if r.get('warnings'):
                results_text += f"   Warnings: {r['warnings']}\n"
    else:
        results_text = "No previous results yet. Start with baseline models."

    # Default allowed models
    if allowed_models is None:
        allowed_models = [
            "logistic_regression", "random_forest", "gradient_boosting",
            "decision_tree", "svm", "knn", "naive_bayes", "extra_trees", "adaboost"
        ]

    return RECIPE_GENERATION_PROMPT.format(
        profile_summary=profile_summary,
        previous_results=results_text,
        remaining_runs=remaining_runs,
        allowed_models=", ".join(allowed_models),
        primary_metric=primary_metric,
        recipe_schema=json.dumps(RECIPE_SCHEMA_FOR_LLM, indent=2),
        focus_area=focus_area,
    )


def format_analysis_prompt(
    profile_summary: str,
    all_results: list[dict],
    best_model: dict | None,
) -> str:
    """
    Format the analysis prompt.

    Args:
        profile_summary: Text summary of data profile.
        all_results: List of all result dictionaries.
        best_model: Best model result dictionary.

    Returns:
        Formatted prompt string.
    """
    # Format all results
    results_text = ""
    for r in all_results:
        results_text += (
            f"- {r.get('model_family', 'unknown')} ({r.get('recipe_id', '')}): "
            f"{r.get('primary_metric', 'metric')}={r.get('primary_score', 0):.4f}\n"
        )

    # Format best model
    if best_model:
        best_text = (
            f"Model: {best_model.get('model_family', 'unknown')}\n"
            f"Recipe: {best_model.get('recipe_id', '')}\n"
            f"Score: {best_model.get('primary_score', 0):.4f}\n"
            f"Metrics: {json.dumps(best_model.get('metrics', {}), indent=2)}"
        )
    else:
        best_text = "No models trained yet."

    return ANALYSIS_PROMPT.format(
        profile_summary=profile_summary,
        all_results=results_text,
        best_model=best_text,
    )


def get_focus_area(profile: dict, results: list[dict]) -> str:
    """
    Determine focus area based on profile and results.

    Args:
        profile: Data profile dictionary.
        results: Previous results.

    Returns:
        Focus area string.
    """
    focus_areas = []

    # Check for class imbalance
    if profile.get("target", {}).get("is_severely_imbalanced"):
        focus_areas.append("handling class imbalance (try class_weight='balanced', PR-AUC metric)")

    # Check for high missing data
    high_missing = [
        c["name"] for c in profile.get("columns", [])
        if c.get("high_missing", False)
    ]
    if high_missing:
        focus_areas.append(f"handling missing data in columns: {high_missing[:3]}")

    # Check for high cardinality
    high_card = [
        c["name"] for c in profile.get("columns", [])
        if c.get("high_cardinality", False)
    ]
    if high_card:
        focus_areas.append(f"encoding high-cardinality categoricals: {high_card[:3]}")

    # If we have results, check performance trends
    if results:
        scores = [r.get("primary_score", 0) for r in results]
        if max(scores) - min(scores) < 0.02:
            focus_areas.append("trying different model families (current models performing similarly)")

        # Check for high variance
        high_variance = any(r.get("primary_score_std", 0) > 0.05 for r in results)
        if high_variance:
            focus_areas.append("reducing variance (stronger regularization, simpler models)")

    if not focus_areas:
        focus_areas.append("general improvement through hyperparameter tuning")

    return "; ".join(focus_areas)
