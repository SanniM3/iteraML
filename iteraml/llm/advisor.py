"""LLM Advisor for recipe generation and analysis."""

import json
import os
from typing import Any

from openai import OpenAI

from iteraml.llm.prompts import (
    SYSTEM_PROMPT,
    format_analysis_prompt,
    format_recipe_generation_prompt,
    get_focus_area,
)
from iteraml.recipes.schema import Recipe
from iteraml.recipes.validator import RecipeValidator
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class LLMAdvisor:
    """LLM-based advisor for proposing and analyzing experiments."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        profile: dict[str, Any] | None = None,
        max_retries: int = 2,
        temperature: float = 0.7,
    ):
        """
        Initialize the LLM advisor.

        Args:
            model: OpenAI model to use.
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var).
            profile: Data profile for context.
            max_retries: Maximum retries for failed requests.
            temperature: Sampling temperature.
        """
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.profile = profile

        # Initialize OpenAI client
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            logger.warning(
                "No OpenAI API key found. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter. LLM features will be disabled."
            )
            self._client = None
        else:
            self._client = OpenAI(api_key=api_key)

        # Validator for recipe validation
        self._validator = RecipeValidator(profile=profile)

    def set_profile(self, profile: dict[str, Any]) -> None:
        """Update the data profile."""
        self.profile = profile
        self._validator = RecipeValidator(profile=profile)

    def propose_recipes(
        self,
        profile_summary: str,
        previous_results: list[dict[str, Any]],
        remaining_runs: int,
        primary_metric: str = "f1",
        allowed_models: list[str] | None = None,
    ) -> tuple[list[Recipe], str]:
        """
        Propose new experiment recipes.

        Args:
            profile_summary: Text summary of data profile.
            previous_results: List of previous result dictionaries.
            remaining_runs: Remaining experiment budget.
            primary_metric: Primary metric to optimize.
            allowed_models: List of allowed model families.

        Returns:
            Tuple of (list of valid Recipe objects, analysis text).
        """
        if self._client is None:
            logger.warning("LLM not available, returning fallback recipes")
            return self._get_fallback_recipes(primary_metric), "LLM not available"

        # Determine focus area
        focus_area = "general improvement"
        if self.profile:
            focus_area = get_focus_area(self.profile, previous_results)

        # Format prompt
        prompt = format_recipe_generation_prompt(
            profile_summary=profile_summary,
            previous_results=previous_results,
            remaining_runs=remaining_runs,
            primary_metric=primary_metric,
            focus_area=focus_area,
            allowed_models=allowed_models,
        )

        # Call LLM with retries
        for attempt in range(self.max_retries + 1):
            try:
                response = self._call_llm(prompt)
                recipes, analysis = self._parse_recipe_response(response)

                if recipes:
                    logger.info(f"LLM proposed {len(recipes)} recipes")
                    return recipes, analysis
                else:
                    logger.warning(f"Attempt {attempt + 1}: No valid recipes parsed")

            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")

                if attempt == self.max_retries:
                    logger.error("All LLM attempts failed, using fallback recipes")
                    return self._get_fallback_recipes(primary_metric), f"LLM failed: {e}"

        return self._get_fallback_recipes(primary_metric), "Failed to generate recipes"

    def analyze_results(
        self,
        profile_summary: str,
        all_results: list[dict[str, Any]],
        best_model: dict[str, Any] | None,
    ) -> str:
        """
        Generate analysis of experiment results.

        Args:
            profile_summary: Text summary of data profile.
            all_results: List of all result dictionaries.
            best_model: Best model result dictionary.

        Returns:
            Analysis text.
        """
        if self._client is None:
            return self._generate_fallback_analysis(all_results, best_model)

        prompt = format_analysis_prompt(
            profile_summary=profile_summary,
            all_results=all_results,
            best_model=best_model,
        )

        try:
            response = self._call_llm(prompt, is_json=False)
            return response
        except Exception as e:
            logger.warning(f"Analysis generation failed: {e}")
            return self._generate_fallback_analysis(all_results, best_model)

    def _call_llm(self, prompt: str, is_json: bool = True) -> str:
        """
        Call the LLM API.

        Args:
            prompt: User prompt.
            is_json: Whether to request JSON response.

        Returns:
            Response text.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 2000,
        }

        if is_json:
            kwargs["response_format"] = {"type": "json_object"}

        logger.debug(f"Calling {self.model}")
        response = self._client.chat.completions.create(**kwargs)

        content = response.choices[0].message.content
        logger.debug(f"LLM response length: {len(content)} chars")

        return content

    def _parse_recipe_response(
        self, response: str
    ) -> tuple[list[Recipe], str]:
        """
        Parse LLM response into recipes.

        Args:
            response: Raw LLM response.

        Returns:
            Tuple of (list of Recipe objects, analysis text).
        """
        try:
            data = json.loads(response)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            return [], f"JSON parse error: {e}"

        analysis = data.get("analysis", "")
        recipe_dicts = data.get("recipes", [])

        if not isinstance(recipe_dicts, list):
            logger.error("Response 'recipes' is not a list")
            return [], analysis

        valid_recipes = []
        for recipe_dict in recipe_dicts:
            # Auto-correct common issues
            recipe_dict = self._validator.auto_correct(recipe_dict)

            # Validate
            is_valid, errors = self._validator.validate(recipe_dict)

            if is_valid:
                try:
                    recipe = Recipe(**recipe_dict)
                    valid_recipes.append(recipe)
                except Exception as e:
                    logger.warning(f"Failed to create Recipe: {e}")
            else:
                logger.warning(f"Invalid recipe: {errors}")

        return valid_recipes, analysis

    def _get_fallback_recipes(self, primary_metric: str) -> list[Recipe]:
        """
        Get fallback recipes when LLM is unavailable.

        Args:
            primary_metric: Primary metric.

        Returns:
            List of fallback recipes.
        """
        logger.info("Using fallback recipes")

        recipes = [
            # Gradient boosting with balanced classes
            Recipe(
                recipe_id="fallback_gbdt_balanced",
                name="Gradient Boosting (Balanced)",
                explanation="Tree-based ensemble with class balancing",
                model={
                    "family": "gradient_boosting",
                    "params": {"max_iter": 100, "max_depth": 5, "learning_rate": 0.1},
                    "class_weight": "none",
                },
                primary_metric=primary_metric,
            ),
            # Logistic regression with stronger regularization
            Recipe(
                recipe_id="fallback_logreg_reg",
                name="Logistic Regression (Regularized)",
                explanation="Linear model with stronger regularization",
                preprocessing={
                    "scaling": "standard",
                    "missing_strategy": "median",
                },
                model={
                    "family": "logistic_regression",
                    "params": {"C": 0.1, "max_iter": 1000},
                    "class_weight": "balanced",
                },
                primary_metric=primary_metric,
            ),
        ]

        return recipes

    def _generate_fallback_analysis(
        self,
        all_results: list[dict[str, Any]],
        best_model: dict[str, Any] | None,
    ) -> str:
        """
        Generate basic analysis without LLM.

        Args:
            all_results: All results.
            best_model: Best model.

        Returns:
            Analysis text.
        """
        if not all_results:
            return "No experiments have been run yet."

        lines = ["## Experiment Analysis\n"]

        # Best model summary
        if best_model:
            lines.append(f"### Best Model: {best_model.get('model_family', 'Unknown')}")
            lines.append(f"- Recipe: {best_model.get('recipe_id', 'N/A')}")
            lines.append(
                f"- {best_model.get('primary_metric', 'Score')}: "
                f"{best_model.get('primary_score', 0):.4f} "
                f"(±{best_model.get('primary_score_std', 0):.4f})"
            )
            lines.append("")

        # Summary statistics
        scores = [r.get("primary_score", 0) for r in all_results]
        lines.append("### Summary Statistics")
        lines.append(f"- Total experiments: {len(all_results)}")
        lines.append(f"- Best score: {max(scores):.4f}")
        lines.append(f"- Worst score: {min(scores):.4f}")
        lines.append(f"- Score range: {max(scores) - min(scores):.4f}")
        lines.append("")

        # Models tried
        models = set(r.get("model_family", "") for r in all_results)
        lines.append(f"### Models Evaluated")
        lines.append(f"- {', '.join(models)}")

        return "\n".join(lines)

    def is_available(self) -> bool:
        """Check if LLM is available."""
        return self._client is not None
