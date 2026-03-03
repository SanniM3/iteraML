"""Data profiling for generating profile.json."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from iteraml.config import (
    HIGH_CARDINALITY_THRESHOLD,
    IMBALANCE_RATIO_SEVERE,
    LEAKAGE_CORRELATION_THRESHOLD,
    LEAKAGE_MUTUAL_INFO_THRESHOLD,
    MISSING_THRESHOLD_DROP,
    MISSING_THRESHOLD_HIGH,
    NEAR_ZERO_VARIANCE_THRESHOLD,
)
from iteraml.data.loader import DatasetLoader
from iteraml.utils.logging import get_logger

logger = get_logger(__name__)


class DataProfiler:
    """Generate comprehensive data profiles for ML pipelines."""

    def __init__(self, loader: DatasetLoader):
        """
        Initialize the profiler.

        Args:
            loader: A loaded DatasetLoader instance.
        """
        self.loader = loader
        self._profile: dict[str, Any] | None = None

    def profile(self) -> dict[str, Any]:
        """
        Generate comprehensive data profile.

        Returns:
            Profile dictionary with dataset statistics and recommendations.
        """
        logger.info("Generating data profile...")

        X = self.loader.X
        y = self.loader.y

        profile = {
            "dataset": self._profile_dataset(),
            "target": self._profile_target(y),
            "columns": self._profile_columns(X),
            "leakage_checks": self._check_leakage(X, y),
            "split_recommendation": self._recommend_split(X, y),
            "warnings": [],
        }

        # Add warnings
        profile["warnings"] = self._generate_warnings(profile)

        self._profile = profile
        logger.info("Profile generation complete")

        return profile

    def _profile_dataset(self) -> dict[str, Any]:
        """Profile overall dataset characteristics."""
        metadata = self.loader.get_metadata()
        y = self.loader.y

        # Determine task type
        n_classes = y.nunique()
        task = "binary" if n_classes == 2 else "multiclass"

        return {
            "n_rows": metadata["n_rows"],
            "n_cols": metadata["n_features"],
            "target_name": self.loader.target_column,
            "task": task,
            "n_classes": n_classes,
            "dataset_hash": metadata["dataset_hash"],
        }

    def _profile_target(self, y: pd.Series) -> dict[str, Any]:
        """Profile target variable."""
        class_counts = y.value_counts().to_dict()
        class_counts = {str(k): int(v) for k, v in class_counts.items()}

        counts = list(class_counts.values())
        majority = max(counts)
        minority = min(counts)
        imbalance_ratio = majority / minority if minority > 0 else float("inf")

        # Suggest appropriate metrics based on imbalance
        if imbalance_ratio > IMBALANCE_RATIO_SEVERE:
            suggested_metrics = ["pr_auc", "f1", "balanced_accuracy"]
        elif imbalance_ratio > 3:
            suggested_metrics = ["f1", "roc_auc", "balanced_accuracy"]
        else:
            suggested_metrics = ["f1", "roc_auc", "accuracy"]

        return {
            "class_counts": class_counts,
            "imbalance_ratio": round(imbalance_ratio, 2),
            "is_severely_imbalanced": imbalance_ratio > IMBALANCE_RATIO_SEVERE,
            "suggested_metrics": suggested_metrics,
        }

    def _profile_columns(self, X: pd.DataFrame) -> list[dict[str, Any]]:
        """Profile each feature column."""
        columns = []
        column_types = self.loader.column_types

        for col in X.columns:
            col_profile = self._profile_single_column(X[col], col, column_types.get(col))
            columns.append(col_profile)

        return columns

    def _profile_single_column(
        self, series: pd.Series, col_name: str, inferred_type: str | None
    ) -> dict[str, Any]:
        """Profile a single column."""
        n_total = len(series)
        n_missing = series.isna().sum()
        missing_pct = n_missing / n_total if n_total > 0 else 0.0

        n_unique = series.nunique()
        unique_pct = n_unique / n_total if n_total > 0 else 0.0

        profile = {
            "name": col_name,
            "inferred_type": inferred_type or "unknown",
            "missing_count": int(n_missing),
            "missing_pct": round(missing_pct, 4),
            "unique_count": int(n_unique),
            "unique_pct": round(unique_pct, 4),
            "should_drop": missing_pct > MISSING_THRESHOLD_DROP,
            "high_missing": missing_pct > MISSING_THRESHOLD_HIGH,
            "high_cardinality": n_unique > HIGH_CARDINALITY_THRESHOLD,
        }

        # Add type-specific stats
        if inferred_type == "numeric":
            profile.update(self._numeric_stats(series))
        elif inferred_type in ("categorical", "bool"):
            profile.update(self._categorical_stats(series))

        return profile

    def _numeric_stats(self, series: pd.Series) -> dict[str, Any]:
        """Compute statistics for numeric columns."""
        clean = series.dropna()

        if len(clean) == 0:
            return {"stats": {}}

        stats = {
            "mean": float(clean.mean()),
            "std": float(clean.std()),
            "min": float(clean.min()),
            "max": float(clean.max()),
            "median": float(clean.median()),
            "q1": float(clean.quantile(0.25)),
            "q3": float(clean.quantile(0.75)),
        }

        # Check for near-zero variance
        variance = clean.var()
        mean_abs = abs(clean.mean()) + 1e-10
        variance_ratio = variance / (mean_abs**2) if mean_abs != 0 else 0

        stats["near_zero_variance"] = variance_ratio < NEAR_ZERO_VARIANCE_THRESHOLD
        stats["has_outliers"] = self._detect_outliers(clean)

        return {"stats": stats}

    def _detect_outliers(self, series: pd.Series) -> bool:
        """Detect if column has significant outliers using IQR method."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_pct = ((series < lower) | (series > upper)).mean()
        return outlier_pct > 0.05  # More than 5% outliers

    def _categorical_stats(self, series: pd.Series) -> dict[str, Any]:
        """Compute statistics for categorical columns."""
        value_counts = series.value_counts()
        top_k = 5

        top_values = value_counts.head(top_k).to_dict()
        top_values = {str(k): int(v) for k, v in top_values.items()}

        return {
            "stats": {
                "top_values": top_values,
                "mode": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "mode_frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
            }
        }

    def _check_leakage(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        """Check for potential data leakage."""
        suspicious_columns = []

        # Get numeric columns for correlation check
        numeric_cols = self.loader.get_numeric_columns()

        if len(numeric_cols) > 0:
            # Encode target if categorical
            if y.dtype == object:
                y_encoded = pd.factorize(y)[0]
            else:
                y_encoded = y.values

            # Check correlations with target
            for col in numeric_cols:
                col_data = X[col].dropna()
                if len(col_data) == 0:
                    continue

                # Align indices
                common_idx = col_data.index.intersection(
                    pd.Index(range(len(y_encoded)))
                )
                if len(common_idx) < 10:
                    continue

                try:
                    corr = abs(np.corrcoef(X.loc[common_idx, col], y_encoded[common_idx])[0, 1])
                    if not np.isnan(corr) and corr > LEAKAGE_CORRELATION_THRESHOLD:
                        suspicious_columns.append({
                            "column": col,
                            "reason": "high_correlation",
                            "value": round(corr, 4),
                        })
                except Exception:
                    pass

            # Mutual information check (sample if large)
            try:
                X_numeric = X[numeric_cols].fillna(X[numeric_cols].median())
                sample_size = min(5000, len(X_numeric))
                if sample_size < len(X_numeric):
                    idx = np.random.RandomState(42).choice(
                        len(X_numeric), sample_size, replace=False
                    )
                    X_sample = X_numeric.iloc[idx]
                    y_sample = y_encoded[idx]
                else:
                    X_sample = X_numeric
                    y_sample = y_encoded

                mi_scores = mutual_info_classif(
                    X_sample, y_sample, random_state=42, n_neighbors=3
                )

                # Normalize MI scores
                max_mi = max(mi_scores) if max(mi_scores) > 0 else 1
                for i, col in enumerate(numeric_cols):
                    normalized_mi = mi_scores[i] / max_mi
                    if normalized_mi > LEAKAGE_MUTUAL_INFO_THRESHOLD:
                        # Check if not already flagged
                        if not any(s["column"] == col for s in suspicious_columns):
                            suspicious_columns.append({
                                "column": col,
                                "reason": "high_mutual_info",
                                "value": round(normalized_mi, 4),
                            })
            except Exception as e:
                logger.debug(f"MI check failed: {e}")

        # Check for duplicate risk
        id_cols = self.loader.get_id_columns()
        duplicate_risk = len(id_cols) > 0

        return {
            "suspicious_columns": suspicious_columns,
            "duplicates_across_splits_risk": duplicate_risk,
            "id_columns_detected": id_cols,
        }

    def _recommend_split(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        """Recommend appropriate split strategy."""
        datetime_cols = self.loader.get_datetime_columns()

        # Default to stratified k-fold
        recommendation = {
            "method": "stratified_kfold",
            "rationale": "Standard stratified cross-validation preserves class distribution.",
        }

        # Check for time-based data
        if len(datetime_cols) > 0:
            # Check if there's a natural time ordering
            for col in datetime_cols:
                try:
                    dates = pd.to_datetime(X[col])
                    if dates.is_monotonic_increasing or dates.is_monotonic_decreasing:
                        recommendation = {
                            "method": "time_split",
                            "time_column": col,
                            "rationale": f"Column '{col}' shows temporal ordering; "
                            "time-based split prevents future data leakage.",
                        }
                        break
                except Exception:
                    pass

        # Check for group structure (if ID columns present)
        id_cols = self.loader.get_id_columns()
        if len(id_cols) > 0:
            # If we have non-unique IDs that could indicate groups
            for col in id_cols:
                n_unique = X[col].nunique()
                n_total = len(X)
                if n_unique < n_total * 0.5:  # Less than 50% unique
                    recommendation = {
                        "method": "group_kfold",
                        "group_column": col,
                        "rationale": f"Column '{col}' appears to contain group identifiers; "
                        "group-based split prevents data leakage across related samples.",
                    }
                    break

        return recommendation

    def _generate_warnings(self, profile: dict[str, Any]) -> list[str]:
        """Generate warnings based on profile."""
        warnings = []

        # Imbalance warning
        if profile["target"]["is_severely_imbalanced"]:
            warnings.append(
                f"Severe class imbalance detected (ratio: {profile['target']['imbalance_ratio']}). "
                "Consider using class weights or PR-AUC metric."
            )

        # Leakage warning
        if len(profile["leakage_checks"]["suspicious_columns"]) > 0:
            cols = [s["column"] for s in profile["leakage_checks"]["suspicious_columns"]]
            warnings.append(
                f"Potential leakage detected in columns: {cols}. Review before training."
            )

        # High missing columns
        high_missing = [
            c["name"] for c in profile["columns"]
            if c.get("high_missing", False)
        ]
        if high_missing:
            warnings.append(
                f"Columns with >30% missing values: {high_missing}. "
                "Consider dropping or careful imputation."
            )

        # Columns to drop
        drop_cols = [c["name"] for c in profile["columns"] if c.get("should_drop", False)]
        if drop_cols:
            warnings.append(f"Columns recommended for dropping (>95% missing): {drop_cols}")

        # ID columns in features
        id_cols = profile["leakage_checks"]["id_columns_detected"]
        if id_cols:
            warnings.append(
                f"ID-like columns detected in features: {id_cols}. "
                "Consider excluding from model training."
            )

        return warnings

    def save(self, output_path: Path) -> None:
        """
        Save profile to JSON file.

        Args:
            output_path: Path for output file.
        """
        if self._profile is None:
            raise RuntimeError("Profile not generated. Call profile() first.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(self._profile, f, indent=2, default=str)

        logger.info(f"Profile saved to {output_path}")

    def get_profile(self) -> dict[str, Any]:
        """Get the generated profile."""
        if self._profile is None:
            raise RuntimeError("Profile not generated. Call profile() first.")
        return self._profile

    def get_summary_for_llm(self) -> str:
        """
        Get a text summary of the profile for LLM consumption.

        Returns:
            Human-readable summary string.
        """
        if self._profile is None:
            raise RuntimeError("Profile not generated. Call profile() first.")

        p = self._profile
        lines = [
            "## Dataset Profile Summary",
            "",
            f"- **Rows**: {p['dataset']['n_rows']:,}",
            f"- **Features**: {p['dataset']['n_cols']}",
            f"- **Task**: {p['dataset']['task']} classification ({p['dataset']['n_classes']} classes)",
            f"- **Imbalance ratio**: {p['target']['imbalance_ratio']}",
            "",
            "### Target Distribution",
        ]

        for cls, count in p["target"]["class_counts"].items():
            pct = count / p["dataset"]["n_rows"] * 100
            lines.append(f"  - {cls}: {count:,} ({pct:.1f}%)")

        lines.extend([
            "",
            "### Feature Types",
        ])

        type_counts: dict[str, int] = {}
        for col in p["columns"]:
            t = col["inferred_type"]
            type_counts[t] = type_counts.get(t, 0) + 1

        for t, count in sorted(type_counts.items()):
            lines.append(f"  - {t}: {count}")

        if p["warnings"]:
            lines.extend(["", "### Warnings"])
            for w in p["warnings"]:
                lines.append(f"  - {w}")

        lines.extend([
            "",
            f"### Recommended split: {p['split_recommendation']['method']}",
            f"  Rationale: {p['split_recommendation']['rationale']}",
        ])

        return "\n".join(lines)
