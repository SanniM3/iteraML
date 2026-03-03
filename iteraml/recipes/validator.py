"""Recipe validation against schema and constraints."""

from typing import Any

from pydantic import ValidationError

from iteraml.config import HYPERPARAMETER_BOUNDS, SUPPORTED_MODEL_FAMILIES
from iteraml.recipes.library import ModelLibrary
from iteraml.recipes.schema import Recipe
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class RecipeValidationError(Exception):
    """Raised when recipe validation fails."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(f"Recipe validation failed: {errors}")


class RecipeValidator:
    """Validate recipes against schema and constraints."""

    def __init__(self, profile: dict[str, Any] | None = None):
        """
        Initialize the validator.

        Args:
            profile: Data profile for context-aware validation.
        """
        self.profile = profile
        self._available_models = ModelLibrary.get_available_families()

    def validate(self, recipe: Recipe | dict[str, Any]) -> tuple[bool, list[str]]:
        """
        Validate a recipe.

        Args:
            recipe: Recipe instance or dictionary.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors = []

        # Convert dict to Recipe if needed
        if isinstance(recipe, dict):
            try:
                recipe = Recipe(**recipe)
            except ValidationError as e:
                for err in e.errors():
                    loc = " -> ".join(str(x) for x in err["loc"])
                    errors.append(f"{loc}: {err['msg']}")
                return False, errors

        # Validate model availability
        if recipe.model.family not in self._available_models:
            errors.append(
                f"Model family '{recipe.model.family}' not available. "
                f"Available: {self._available_models}"
            )

        # Validate hyperparameters
        param_errors = self._validate_hyperparameters(
            recipe.model.family, recipe.model.params
        )
        errors.extend(param_errors)

        # Validate preprocessing against profile
        if self.profile:
            profile_errors = self._validate_against_profile(recipe)
            errors.extend(profile_errors)

        # Check for potential leakage
        leakage_errors = self._check_leakage_risks(recipe)
        errors.extend(leakage_errors)

        return len(errors) == 0, errors

    def _validate_hyperparameters(
        self, family: str, params: dict[str, Any]
    ) -> list[str]:
        """Validate hyperparameters are within bounds."""
        errors = []
        bounds = HYPERPARAMETER_BOUNDS.get(family, {})

        for param, value in params.items():
            if param in bounds:
                min_val, max_val = bounds[param]
                if not (min_val <= value <= max_val):
                    errors.append(
                        f"Hyperparameter {param}={value} out of bounds "
                        f"[{min_val}, {max_val}] for {family}"
                    )

        return errors

    def _validate_against_profile(self, recipe: Recipe) -> list[str]:
        """Validate recipe against data profile."""
        errors = []

        if not self.profile:
            return errors

        # Check if target encoding is used without high cardinality columns
        if recipe.preprocessing.categorical_encoding == "target_encoding":
            high_card_cols = [
                c["name"]
                for c in self.profile.get("columns", [])
                if c.get("high_cardinality", False)
            ]
            if not high_card_cols:
                # Warning, not error - target encoding can still work
                logger.warning(
                    "Target encoding requested but no high-cardinality columns detected"
                )

        # Check if text handling is enabled but no text columns
        if recipe.preprocessing.text_handling != "none":
            has_text = any(
                c.get("inferred_type") == "text"
                for c in self.profile.get("columns", [])
            )
            if not has_text:
                errors.append(
                    "Text handling enabled but no text columns detected in profile"
                )

        # Check if datetime handling is enabled but no datetime columns
        if recipe.preprocessing.datetime_handling != "none":
            has_datetime = any(
                c.get("inferred_type") == "datetime"
                for c in self.profile.get("columns", [])
            )
            if not has_datetime:
                # Just a warning - might be inferrable at runtime
                logger.warning(
                    "Datetime handling enabled but no datetime columns detected"
                )

        # Check split configuration
        if recipe.evaluation.split_type == "group_kfold":
            if not recipe.evaluation.group_column:
                errors.append("group_kfold split requires group_column to be specified")

        if recipe.evaluation.split_type == "time_split":
            has_time = any(
                c.get("inferred_type") == "datetime"
                for c in self.profile.get("columns", [])
            )
            if not has_time and not recipe.evaluation.time_column:
                logger.warning(
                    "time_split requested but no datetime column specified or detected"
                )

        return errors

    def _check_leakage_risks(self, recipe: Recipe) -> list[str]:
        """Check for potential data leakage in recipe."""
        errors = []

        # Target encoding without proper CV is a leakage risk
        # But our TargetEncoder uses built-in CV-safe encoding, so we just warn
        if recipe.preprocessing.categorical_encoding == "target_encoding":
            logger.info(
                "Target encoding enabled - using CV-safe implementation to prevent leakage"
            )

        # Check if suspicious columns from profile are not being dropped
        if self.profile:
            suspicious = self.profile.get("leakage_checks", {}).get(
                "suspicious_columns", []
            )
            drop_cols = set(recipe.preprocessing.drop_columns)

            for sus in suspicious:
                col = sus["column"]
                if col not in drop_cols:
                    logger.warning(
                        f"Suspicious column '{col}' ({sus['reason']}: {sus['value']}) "
                        "not in drop_columns. Consider reviewing."
                    )

        return errors

    def validate_and_parse(self, recipe_dict: dict[str, Any]) -> Recipe | None:
        """
        Validate and parse a recipe dictionary.

        Args:
            recipe_dict: Recipe as dictionary.

        Returns:
            Recipe instance if valid, None otherwise.
        """
        is_valid, errors = self.validate(recipe_dict)

        if not is_valid:
            logger.error(f"Recipe validation failed: {errors}")
            return None

        try:
            return Recipe(**recipe_dict)
        except ValidationError as e:
            logger.error(f"Recipe parsing failed: {e}")
            return None

    def validate_batch(
        self, recipes: list[dict[str, Any]]
    ) -> tuple[list[Recipe], list[dict[str, Any]]]:
        """
        Validate a batch of recipes.

        Args:
            recipes: List of recipe dictionaries.

        Returns:
            Tuple of (valid recipes, invalid recipe dicts with errors).
        """
        valid = []
        invalid = []

        for recipe_dict in recipes:
            is_valid, errors = self.validate(recipe_dict)

            if is_valid:
                try:
                    valid.append(Recipe(**recipe_dict))
                except ValidationError as e:
                    invalid.append({"recipe": recipe_dict, "errors": str(e)})
            else:
                invalid.append({"recipe": recipe_dict, "errors": errors})

        logger.info(f"Validated {len(recipes)} recipes: {len(valid)} valid, {len(invalid)} invalid")

        return valid, invalid

    def auto_correct(self, recipe_dict: dict[str, Any]) -> dict[str, Any]:
        """
        Attempt to auto-correct common issues in recipes.

        Args:
            recipe_dict: Recipe dictionary.

        Returns:
            Corrected recipe dictionary.
        """
        corrected = recipe_dict.copy()

        # Ensure model section exists
        if "model" not in corrected:
            corrected["model"] = {"family": "logistic_regression", "params": {}}

        # Ensure preprocessing section exists
        if "preprocessing" not in corrected:
            corrected["preprocessing"] = {}

        # Clip hyperparameters to bounds
        model_family = corrected.get("model", {}).get("family", "")
        params = corrected.get("model", {}).get("params", {})
        bounds = HYPERPARAMETER_BOUNDS.get(model_family, {})

        for param, value in list(params.items()):
            if param in bounds:
                min_val, max_val = bounds[param]
                if isinstance(value, (int, float)):
                    clipped = max(min_val, min(max_val, value))
                    if clipped != value:
                        logger.info(
                            f"Auto-corrected {param}: {value} -> {clipped}"
                        )
                        params[param] = clipped

        corrected["model"]["params"] = params

        return corrected
