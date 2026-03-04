"""
evaluation_report.py
====================
Phase 5: Business Value Phase — Evaluation metrics and audit analytics.

Responsibilities:
    - Standard classification metrics: Precision, Recall, F1, AUC-ROC.
    - Confusion matrix with cost-weighted annotation.
    - The "Top 1%" Metric: Decision-Certainty Heatmap (confidence vs. actual outcome).
    - Human-Audit Analysis: Audit Rate, Precision-in-Audit-Zone, routing breakdown.
    - Full PDF/PNG report generation.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

OUTPUT_DIR = Path("evaluation_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Reject zone boundaries (must match training_testing.py)
REJECT_LOWER: float = 0.40
REJECT_UPPER: float = 0.60


class ModelEvaluator:
    """Comprehensive evaluation and audit reporting for the credit risk model.

    Attributes:
        y_true (np.ndarray): Ground-truth binary labels.
        y_prob (np.ndarray): Predicted probabilities of default.
        decisions (np.ndarray): Decision strings (APPROVE / DECLINE / AUDIT).
        output_dir (Path): Directory for saving plots.

    Example:
        >>> evaluator = ModelEvaluator(y_true, y_prob, decisions)
        >>> evaluator.run_full_report()
    """

    def __init__(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        decisions: np.ndarray,
        output_dir: str = "evaluation_outputs",
    ) -> None:
        """Initialise ModelEvaluator with prediction arrays.

        Args:
            y_true: Ground-truth binary labels (0=Fully Paid, 1=Charged Off).
            y_prob: Predicted probabilities of default (float in [0, 1]).
            decisions: Array of decision strings ('APPROVE', 'DECLINE', 'AUDIT').
            output_dir: Directory to write output plots.
        """
        self.y_true = np.asarray(y_true)
        self.y_prob = np.asarray(y_prob)
        self.decisions = np.asarray(decisions)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Binary predictions using 0.5 threshold for metrics
        self.y_pred = (self.y_prob >= 0.5).astype(int)

        logger.info(
            "ModelEvaluator initialised | n_samples=%d | default_rate=%.2f%%",
            len(y_true), np.mean(y_true) * 100,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_full_report(self) -> Dict:
        """Execute the complete evaluation pipeline and save all outputs.

        Returns:
            Dict: Summary of all computed metrics.
        """
        logger.info("=== ModelEvaluator: Full Report START ===")

        metrics = self.compute_standard_metrics()
        audit_metrics = self.compute_audit_metrics()
        self.plot_roc_curve()
        self.plot_precision_recall_curve()
        self.plot_confusion_matrix()
        self.plot_decision_certainty_heatmap()
        self.plot_probability_distribution()

        summary = {**metrics, **audit_metrics}
        self._print_summary(summary)

        logger.info("=== ModelEvaluator: Full Report COMPLETE ===")
        return summary

    # ------------------------------------------------------------------
    # Standard Metrics
    # ------------------------------------------------------------------

    def compute_standard_metrics(self) -> Dict:
        """Compute classification metrics: Precision, Recall, F1, AUC-ROC, AUC-PR.

        Returns:
            Dict: Dictionary of metric name → value.
        """
        auc_roc = roc_auc_score(self.y_true, self.y_prob)
        auc_pr = average_precision_score(self.y_true, self.y_prob)
        report = classification_report(
            self.y_true, self.y_pred,
            target_names=["Fully Paid", "Charged Off"],
            output_dict=True,
        )

        metrics = {
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "precision_default": report["Charged Off"]["precision"],
            "recall_default": report["Charged Off"]["recall"],
            "f1_default": report["Charged Off"]["f1-score"],
            "precision_fullypaid": report["Fully Paid"]["precision"],
            "recall_fullypaid": report["Fully Paid"]["recall"],
            "f1_fullypaid": report["Fully Paid"]["f1-score"],
            "accuracy": report["accuracy"],
        }

        logger.info(
            "Standard metrics | AUC-ROC: %.4f | AUC-PR: %.4f | F1(default): %.4f",
            auc_roc, auc_pr, metrics["f1_default"],
        )
        return metrics

    # ------------------------------------------------------------------
    # Audit Metrics (the "Top 1%" differentiator)
    # ------------------------------------------------------------------

    def compute_audit_metrics(self) -> Dict:
        """Compute uncertainty-zone audit metrics for the Reject Option.

        Metrics:
            - audit_rate: % of applications sent to human review.
            - audit_precision: Of audited loans, what % were true defaults?
            - auto_approve_rate: % auto-approved.
            - auto_decline_rate: % auto-declined.
            - default_rate_in_audit_zone: True default rate among audited loans.

        Returns:
            Dict: Audit-specific metrics.
        """
        is_audit = self.decisions == "AUDIT"
        is_approve = self.decisions == "APPROVE"
        is_decline = self.decisions == "DECLINE"

        n = len(self.y_true)
        audit_mask = is_audit

        metrics = {
            "n_total": int(n),
            "n_audit": int(is_audit.sum()),
            "n_approve": int(is_approve.sum()),
            "n_decline": int(is_decline.sum()),
            "audit_rate": float(is_audit.mean()),
            "auto_approve_rate": float(is_approve.mean()),
            "auto_decline_rate": float(is_decline.mean()),
        }

        if audit_mask.sum() > 0:
            metrics["default_rate_in_audit_zone"] = float(
                self.y_true[audit_mask].mean()
            )
            # Precision among auto-declined
            decline_mask = is_decline
            if decline_mask.sum() > 0:
                metrics["decline_precision"] = float(
                    self.y_true[decline_mask].mean()
                )
            else:
                metrics["decline_precision"] = np.nan
        else:
            metrics["default_rate_in_audit_zone"] = np.nan
            metrics["decline_precision"] = np.nan

        logger.info(
            "Audit metrics | Audit rate: %.1f%% | Default rate in zone: %.1f%%",
            metrics["audit_rate"] * 100,
            (metrics["default_rate_in_audit_zone"] or 0) * 100,
        )
        return metrics

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_roc_curve(self, filename: str = "roc_curve.png") -> str:
        """Plot AUC-ROC curve with Gini coefficient annotation.

        Args:
            filename: Output filename.

        Returns:
            str: Path to saved plot.
        """
        fpr, tpr, _ = roc_curve(self.y_true, self.y_prob)
        auc_val = auc(fpr, tpr)
        gini = 2 * auc_val - 1

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, color="#e74c3c", lw=2.5, label=f"AUC-ROC = {auc_val:.4f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Classifier")
        ax.fill_between(fpr, tpr, alpha=0.07, color="#e74c3c")
        ax.set_xlabel("False Positive Rate (Fall-Out)", fontsize=11)
        ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
        ax.set_title(
            f"ROC Curve — Credit Default Model\nGini Coefficient: {gini:.4f}",
            fontsize=13,
        )
        ax.legend(fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        path = str(self.output_dir / filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("ROC curve saved → %s", path)
        return path

    def plot_precision_recall_curve(self, filename: str = "pr_curve.png") -> str:
        """Plot Precision-Recall curve — more informative under class imbalance.

        Args:
            filename: Output filename.

        Returns:
            str: Path to saved plot.
        """
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_prob)
        ap = average_precision_score(self.y_true, self.y_prob)
        baseline = self.y_true.mean()

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(recall, precision, color="#3498db", lw=2.5, label=f"AUC-PR = {ap:.4f}")
        ax.axhline(baseline, color="grey", lw=1, linestyle="--", label=f"Baseline = {baseline:.3f}")
        ax.fill_between(recall, precision, alpha=0.07, color="#3498db")
        ax.set_xlabel("Recall", fontsize=11)
        ax.set_ylabel("Precision", fontsize=11)
        ax.set_title("Precision-Recall Curve — Credit Default Model", fontsize=13)
        ax.legend(fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        path = str(self.output_dir / filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("PR curve saved → %s", path)
        return path

    def plot_confusion_matrix(self, filename: str = "confusion_matrix.png") -> str:
        """Plot a styled confusion matrix with actual counts and row-normalised %.

        Args:
            filename: Output filename.

        Returns:
            str: Path to saved plot.
        """
        cm = confusion_matrix(self.y_true, self.y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        labels = np.array([
            [f"{cm[i,j]}\n({cm_norm[i,j]:.1%})" for j in range(2)] for i in range(2)
        ])

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            cm_norm,
            annot=labels,
            fmt="",
            cmap="Blues",
            ax=ax,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"label": "Row-Normalised Rate"},
        )
        ax.set_xticklabels(["Predicted: Paid", "Predicted: Default"])
        ax.set_yticklabels(["Actual: Paid", "Actual: Default"], va="center")
        ax.set_title("Confusion Matrix — Credit Risk Model", fontsize=13, pad=12)
        plt.tight_layout()

        path = str(self.output_dir / filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Confusion matrix saved → %s", path)
        return path

    def plot_decision_certainty_heatmap(
        self, filename: str = "decision_certainty_heatmap.png", bins: int = 20
    ) -> str:
        """Plot the 'Top 1%' Decision-Certainty Heatmap.

        Visualises the 2D density of (predicted probability, actual outcome),
        overlaid with the reject zone boundaries. The heatmap reveals where
        the model is calibrated vs. uncertain, and highlights the audit zone.

        Args:
            filename: Output filename.
            bins: Number of bins along the probability axis.

        Returns:
            str: Path to saved plot.
        """
        logger.info("Generating Decision-Certainty Heatmap …")

        # Build a 2D histogram: x = prob_default, y = actual_outcome
        prob_bins = np.linspace(0, 1, bins + 1)
        heatmap_data = np.zeros((2, bins))  # rows: actual 0/1

        for actual in [0, 1]:
            mask = self.y_true == actual
            probs = self.y_prob[mask]
            counts, _ = np.histogram(probs, bins=prob_bins)
            heatmap_data[actual] = counts

        # Normalise each row
        row_sums = heatmap_data.sum(axis=1, keepdims=True)
        heatmap_norm = heatmap_data / np.where(row_sums == 0, 1, row_sums)

        bin_centers = (prob_bins[:-1] + prob_bins[1:]) / 2

        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
        row_labels = ["Actual: Fully Paid (0)", "Actual: Charged Off (1)"]
        colors = ["#2ecc71", "#e74c3c"]

        for i, (ax, label, color) in enumerate(zip(axes, row_labels, colors)):
            bars = ax.bar(
                bin_centers,
                heatmap_norm[i],
                width=(bin_centers[1] - bin_centers[0]) * 0.9,
                color=color,
                alpha=0.7,
                edgecolor="white",
            )
            # Shade reject zone
            ax.axvspan(REJECT_LOWER, REJECT_UPPER, alpha=0.15, color="orange",
                       label=f"Audit Zone [{REJECT_LOWER}–{REJECT_UPPER}]")
            ax.axvline(REJECT_LOWER, color="orange", lw=1.5, linestyle="--")
            ax.axvline(REJECT_UPPER, color="orange", lw=1.5, linestyle="--")
            ax.set_ylabel("Density", fontsize=10)
            ax.set_title(label, fontsize=11, color=color, fontweight="bold")
            ax.legend(fontsize=9, loc="upper center")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        axes[-1].set_xlabel("Predicted P(Default)", fontsize=11)
        fig.suptitle(
            "Decision-Certainty Heatmap\n"
            "Shows where the model is confident vs. uncertain",
            fontsize=14,
            y=1.01,
        )
        plt.tight_layout()

        path = str(self.output_dir / filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Decision-Certainty Heatmap saved → %s", path)
        return path

    def plot_probability_distribution(
        self, filename: str = "prob_distribution.png"
    ) -> str:
        """Plot distribution of P(default) split by actual outcome and decision.

        Args:
            filename: Output filename.

        Returns:
            str: Path to saved plot.
        """
        fig, ax = plt.subplots(figsize=(10, 5))

        colors = {"Fully Paid": "#2ecc71", "Charged Off": "#e74c3c"}
        for actual, label, color in [
            (0, "Fully Paid", "#2ecc71"),
            (1, "Charged Off", "#e74c3c"),
        ]:
            mask = self.y_true == actual
            ax.hist(
                self.y_prob[mask],
                bins=50,
                alpha=0.55,
                color=color,
                label=label,
                density=True,
            )

        ax.axvspan(REJECT_LOWER, REJECT_UPPER, alpha=0.12, color="orange")
        ax.axvline(REJECT_LOWER, color="darkorange", lw=1.5, linestyle="--")
        ax.axvline(REJECT_UPPER, color="darkorange", lw=1.5, linestyle="--")
        ax.text(
            (REJECT_LOWER + REJECT_UPPER) / 2, ax.get_ylim()[1] * 0.9,
            "AUDIT\nZONE", ha="center", va="top", fontsize=9,
            color="darkorange", fontweight="bold",
        )
        ax.set_xlabel("P(Default)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title("Predicted Probability Distribution by Actual Outcome", fontsize=13)
        ax.legend(fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        path = str(self.output_dir / filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Probability distribution saved → %s", path)
        return path

    # ------------------------------------------------------------------
    # Summary printer
    # ------------------------------------------------------------------

    def _print_summary(self, metrics: Dict) -> None:
        """Print a formatted metrics summary to the logger.

        Args:
            metrics: Combined standard + audit metrics dictionary.
        """
        logger.info("\n%s", "=" * 60)
        logger.info("  CREDIT RISK MODEL — EVALUATION SUMMARY")
        logger.info("=" * 60)
        logger.info("  AUC-ROC:            %.4f", metrics.get("auc_roc", 0))
        logger.info("  AUC-PR:             %.4f", metrics.get("auc_pr", 0))
        logger.info("  F1 (Default):       %.4f", metrics.get("f1_default", 0))
        logger.info("  Recall (Default):   %.4f", metrics.get("recall_default", 0))
        logger.info("  Precision (Default):%.4f", metrics.get("precision_default", 0))
        logger.info("  Accuracy:           %.4f", metrics.get("accuracy", 0))
        logger.info("-" * 60)
        logger.info("  AUDIT ZONE ANALYTICS")
        logger.info("  Audit Rate:         %.1f%%", metrics.get("audit_rate", 0) * 100)
        logger.info("  Auto-Approve Rate:  %.1f%%", metrics.get("auto_approve_rate", 0) * 100)
        logger.info("  Auto-Decline Rate:  %.1f%%", metrics.get("auto_decline_rate", 0) * 100)
        logger.info(
            "  Default Rate (Audit Zone): %.1f%%",
            (metrics.get("default_rate_in_audit_zone") or 0) * 100,
        )
        logger.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import joblib

    model = joblib.load("models/credit_risk_xgb.joblib")
    X_test = pd.read_csv("models/X_test.csv")
    y_test = pd.read_csv("models/y_test.csv").values.ravel()

    y_prob = model.predict_proba(X_test)[:, 1]
    decisions = np.where(
        y_prob < REJECT_LOWER, "APPROVE",
        np.where(y_prob > REJECT_UPPER, "DECLINE", "AUDIT"),
    )

    evaluator = ModelEvaluator(y_true=y_test, y_prob=y_prob, decisions=decisions)
    metrics = evaluator.run_full_report()