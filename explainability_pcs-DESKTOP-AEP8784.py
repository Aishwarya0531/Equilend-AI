"""
explainability_pcs.py
=====================
Phase 4: Trust & Transparency Phase — SHAP + LIME explainability engine.

Responsibilities:
    - Global SHAP summary plots (feature importance across the test set).
    - Local SHAP waterfall plots (single-loan explanation).
    - Human-readable rejection narrative: "Why was this loan flagged?"
    - LIME cross-validation for local explanation consistency checks.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path("explainability_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Thresholds for human-readable narrative generation
NARRATIVE_THRESHOLDS: Dict[str, Dict] = {
    "dti_verified":           {"high": 0.35, "label": "Debt-to-Income ratio"},
    "credit_utilization_ratio":{"high": 0.80, "label": "Credit Utilization"},
    "installment_to_income":   {"high": 0.30, "label": "Installment-to-Income ratio"},
    "fico_avg":                {"low": 620,   "label": "FICO Score"},
    "int_rate":                {"high": 20.0, "label": "Interest Rate"},
}


class ExplainabilityEngine:
    """SHAP and LIME explainability layer for the credit risk model.

    Provides global and local explanations, and generates plain-language
    audit narratives for loans routed to human review.

    Attributes:
        model (XGBClassifier): The fitted XGBoost model to explain.
        feature_names (List[str]): Column names of the feature matrix.
        shap_explainer_ (Optional[shap.TreeExplainer]): Fitted SHAP explainer.
        shap_values_ (Optional[np.ndarray]): Pre-computed SHAP values.

    Example:
        >>> engine = ExplainabilityEngine(model, feature_names=X_test.columns.tolist())
        >>> engine.compute_shap_values(X_test)
        >>> engine.plot_global_summary()
        >>> engine.explain_single_loan(X_test.iloc[[5]])
    """

    def __init__(
        self,
        model: XGBClassifier,
        feature_names: List[str],
        output_dir: str = "explainability_outputs",
    ) -> None:
        """Initialise the ExplainabilityEngine.

        Args:
            model: A fitted XGBClassifier instance.
            feature_names: List of feature column names in the same order as
                           the model was trained on.
            output_dir: Directory to save plot artifacts.
        """
        self.model = model
        self.feature_names = feature_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.shap_explainer_: Optional[shap.TreeExplainer] = None
        self.shap_values_: Optional[np.ndarray] = None

        logger.info(
            "ExplainabilityEngine initialised | %d features", len(feature_names)
        )

    # ------------------------------------------------------------------
    # SHAP Computation
    # ------------------------------------------------------------------

    def compute_shap_values(
        self, X: pd.DataFrame, sample_size: Optional[int] = 2000
    ) -> np.ndarray:
        """Fit a TreeExplainer and compute SHAP values for a dataset.

        For large datasets, a random sample is used to limit memory usage.

        Args:
            X: Feature matrix (full test set or subset).
            sample_size: Max rows to compute SHAP values for. None = all rows.

        Returns:
            np.ndarray: SHAP values array of shape (n_samples, n_features).
        """
        if sample_size and len(X) > sample_size:
            X_sample = X.sample(n=sample_size, random_state=42)
            logger.info(
                "SHAP computation: sampling %d / %d rows", sample_size, len(X)
            )
        else:
            X_sample = X

        logger.info("Fitting SHAP TreeExplainer …")
        self.shap_explainer_ = shap.TreeExplainer(self.model)
        self.shap_values_ = self.shap_explainer_.shap_values(X_sample)

        logger.info(
            "SHAP values computed | shape=%s", self.shap_values_.shape
        )
        return self.shap_values_

    # ------------------------------------------------------------------
    # Global Explanations
    # ------------------------------------------------------------------

    def plot_global_summary(
        self,
        X: pd.DataFrame,
        top_n: int = 20,
        filename: str = "shap_global_summary.png",
    ) -> str:
        """Generate a SHAP beeswarm summary plot for global feature importance.

        Args:
            X: Feature matrix used to compute SHAP values.
            top_n: Number of top features to display.
            filename: Output filename.

        Returns:
            str: Path to the saved plot.

        Raises:
            RuntimeError: If SHAP values haven't been computed yet.
        """
        self._assert_shap_computed()

        logger.info("Generating global SHAP summary plot (top %d features) …", top_n)

        fig, ax = plt.subplots(figsize=(12, 8))
        shap.summary_plot(
            self.shap_values_,
            X.iloc[:len(self.shap_values_)],
            feature_names=self.feature_names,
            max_display=top_n,
            show=False,
            plot_type="dot",
        )
        plt.title(
            "Global Feature Importance — SHAP Beeswarm\n(Red = increases default risk)",
            fontsize=13,
            pad=14,
        )
        plt.tight_layout()
        save_path = str(self.output_dir / filename)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Global SHAP summary saved → %s", save_path)
        return save_path

    def plot_feature_importance_bar(
        self,
        filename: str = "shap_importance_bar.png",
        top_n: int = 15,
    ) -> str:
        """Generate a bar chart of mean absolute SHAP values per feature.

        Args:
            filename: Output filename.
            top_n: Number of features to show.

        Returns:
            str: Path to the saved plot.
        """
        self._assert_shap_computed()

        mean_abs = np.abs(self.shap_values_).mean(axis=0)
        importance_df = (
            pd.DataFrame({"feature": self.feature_names, "importance": mean_abs})
            .sort_values("importance", ascending=True)
            .tail(top_n)
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            importance_df["feature"],
            importance_df["importance"],
            color="#3498db",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xlabel("Mean |SHAP Value|  (impact on model output)")
        ax.set_title(f"Top {top_n} Risk Drivers — Global Feature Importance", fontsize=13)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        save_path = str(self.output_dir / filename)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Feature importance bar chart saved → %s", save_path)
        return save_path

    # ------------------------------------------------------------------
    # Local Explanations
    # ------------------------------------------------------------------

    def explain_single_loan(
        self,
        loan: pd.DataFrame,
        filename: str = "shap_waterfall_single.png",
    ) -> Tuple[str, str]:
        """Generate a SHAP waterfall plot and audit narrative for one loan.

        Args:
            loan: Single-row DataFrame representing the loan application.
            filename: Output filename for the waterfall plot.

        Returns:
            Tuple of (plot_path: str, narrative: str).

        Raises:
            ValueError: If loan DataFrame does not have exactly one row.
        """
        if len(loan) != 1:
            raise ValueError(f"Expected 1-row DataFrame; got {len(loan)} rows.")

        self._assert_explainer_fitted()

        logger.info("Computing local SHAP explanation for single loan …")

        # Compute SHAP values for this single loan
        sv = self.shap_explainer_.shap_values(loan)
        expected = self.shap_explainer_.expected_value
        predicted_prob = float(
            self.model.predict_proba(loan)[0, 1]
        )

        # ── Waterfall plot ───────────────────────────────────────────────────
        shap_explanation = shap.Explanation(
            values=sv[0],
            base_values=expected,
            data=loan.values[0],
            feature_names=self.feature_names,
        )

        fig, ax = plt.subplots(figsize=(12, 7))
        shap.waterfall_plot(shap_explanation, max_display=15, show=False)
        plt.title(
            f"Local SHAP Explanation | P(Default) = {predicted_prob:.1%}",
            fontsize=13,
            pad=12,
        )
        plt.tight_layout()
        plot_path = str(self.output_dir / filename)
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Waterfall plot saved → %s", plot_path)

        # ── Human-readable narrative ─────────────────────────────────────────
        narrative = self._generate_audit_narrative(loan, sv[0], predicted_prob)
        logger.info("Audit narrative generated.")
        return plot_path, narrative

    def _generate_audit_narrative(
        self,
        loan: pd.DataFrame,
        shap_vals: np.ndarray,
        predicted_prob: float,
    ) -> str:
        """Build a plain-language audit report for a flagged loan.

        Identifies the top SHAP contributors and cross-references with
        domain-specific thresholds to generate specific reasons.

        Args:
            loan: Single-row DataFrame of loan features.
            shap_vals: SHAP values array for this loan.
            predicted_prob: Model's predicted probability of default.

        Returns:
            str: Human-readable audit narrative.
        """
        # Rank features by absolute SHAP contribution
        feat_impact = pd.Series(shap_vals, index=self.feature_names)
        top_pos = feat_impact.nlargest(5)   # features increasing risk most
        top_neg = feat_impact.nsmallest(3)  # features decreasing risk most

        lines = [
            "=" * 60,
            "CREDIT RISK AUDIT REPORT",
            "=" * 60,
            f"Decision:          {'⚠ MANUAL AUDIT REQUIRED' if 0.40 <= predicted_prob <= 0.60 else ('✗ DECLINE' if predicted_prob > 0.60 else '✓ APPROVE')}",
            f"P(Default):        {predicted_prob:.1%}",
            f"Uncertainty Zone:  {'YES — flagged for Senior Auditor Review' if 0.40 <= predicted_prob <= 0.60 else 'No'}",
            "",
            "TOP RISK DRIVERS (increasing default probability):",
        ]

        for feat, shap_v in top_pos.items():
            raw_val = loan[feat].values[0] if feat in loan.columns else "N/A"
            threshold_msg = self._get_threshold_message(feat, raw_val)
            lines.append(
                f"  • {feat}: {raw_val:.3g} | SHAP={shap_v:+.4f}{threshold_msg}"
            )

        lines += ["", "TOP MITIGATING FACTORS (decreasing default probability):"]
        for feat, shap_v in top_neg.items():
            raw_val = loan[feat].values[0] if feat in loan.columns else "N/A"
            lines.append(f"  • {feat}: {raw_val:.3g} | SHAP={shap_v:+.4f}")

        lines += [
            "",
            "AUDITOR GUIDANCE:",
            "  1. Review the top risk drivers above against submitted documentation.",
            "  2. Request verification of income and DTI if flagged.",
            "  3. Override is permitted with documented justification.",
            "=" * 60,
        ]

        return "\n".join(lines)

    def _get_threshold_message(self, feature: str, value: float) -> str:
        """Append a threshold warning string if a feature breaches domain limits.

        Args:
            feature: Feature name.
            value: Raw feature value for this loan.

        Returns:
            str: Warning string (empty if within normal bounds).
        """
        spec = NARRATIVE_THRESHOLDS.get(feature)
        if spec is None:
            return ""
        try:
            val = float(value)
            if "high" in spec and val > spec["high"]:
                return f"  ← ⚠ {spec['label']} exceeds threshold ({spec['high']:.0%} limit)"
            if "low" in spec and val < spec["low"]:
                return f"  ← ⚠ {spec['label']} below threshold ({spec['low']} minimum)"
        except (TypeError, ValueError):
            pass
        return ""

    # ------------------------------------------------------------------
    # LIME consistency check
    # ------------------------------------------------------------------

    def lime_consistency_check(
        self,
        X_train: pd.DataFrame,
        loan: pd.DataFrame,
        top_n: int = 10,
    ) -> Dict:
        """Run LIME explanation and compare top features with SHAP.

        Validates local explanation consistency between SHAP and LIME.
        Useful for audit trail and model trust assessment.

        Args:
            X_train: Training data (LIME needs background distribution).
            loan: Single-row DataFrame of the loan to explain.
            top_n: Number of top features to compare.

        Returns:
            Dict with keys 'shap_top', 'lime_top', 'overlap_score'.
        """
        try:
            import lime
            import lime.lime_tabular
        except ImportError:
            logger.warning("LIME not installed. Run: pip install lime")
            return {}

        self._assert_explainer_fitted()

        logger.info("Running LIME consistency check …")

        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train.values,
            feature_names=self.feature_names,
            class_names=["Fully Paid", "Charged Off"],
            mode="classification",
            random_state=42,
        )

        lime_exp = lime_explainer.explain_instance(
            loan.values[0],
            self.model.predict_proba,
            num_features=top_n,
        )

        lime_top = [feat for feat, _ in lime_exp.as_list()]

        # SHAP top features
        sv = self.shap_explainer_.shap_values(loan)[0]
        feat_impact = pd.Series(np.abs(sv), index=self.feature_names)
        shap_top = feat_impact.nlargest(top_n).index.tolist()

        overlap = len(set(shap_top) & set(lime_top))
        overlap_score = overlap / top_n

        logger.info(
            "LIME consistency | Overlap: %d/%d features (%.0f%%)",
            overlap, top_n, overlap_score * 100,
        )

        return {
            "shap_top": shap_top,
            "lime_top": lime_top,
            "overlap_score": overlap_score,
        }

    # ------------------------------------------------------------------
    # Guards
    # ------------------------------------------------------------------

    def _assert_shap_computed(self) -> None:
        """Raise if SHAP values haven't been computed yet."""
        if self.shap_values_ is None:
            raise RuntimeError("Call compute_shap_values() first.")

    def _assert_explainer_fitted(self) -> None:
        """Raise if the SHAP explainer hasn't been fitted yet."""
        if self.shap_explainer_ is None:
            raise RuntimeError("Call compute_shap_values() to fit the explainer.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import joblib
    import sys

    model = joblib.load("models/credit_risk_xgb.joblib")

    # Load a small X_test from disk or stdin for demo
    print("Load X_test.csv for SHAP analysis:")
    X_test = pd.read_csv("models/X_test.csv")

    engine = ExplainabilityEngine(
        model=model,
        feature_names=X_test.columns.tolist(),
    )
    engine.compute_shap_values(X_test, sample_size=500)
    engine.plot_global_summary(X_test)
    engine.plot_feature_importance_bar()

    plot_path, narrative = engine.explain_single_loan(X_test.iloc[[0]])
    print("\n" + narrative)
    print(f"\nWaterfall plot saved → {plot_path}")