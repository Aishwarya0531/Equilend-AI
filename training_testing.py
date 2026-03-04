"""
training_testing.py
===================
Phase 3: Machine Learning Phase — Train, tune, and persist the credit risk model.

Responsibilities:
    - XGBoost with scale_pos_weight for class imbalance.
    - Optuna hyperparameter optimisation (AUC-ROC objective).
    - Uncertainty-Aware "Reject Option" Framework: flag ambiguous predictions.
    - Persist model artifacts via joblib.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Suppress Optuna's per-trial logs (keep only warnings/errors)
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Reject Option: probability interval treated as "uncertain"
REJECT_LOWER: float = 0.40
REJECT_UPPER: float = 0.60

RANDOM_STATE: int = 42
CV_FOLDS: int = 5


class CreditRiskTrainer:
    """Train and persist an uncertainty-aware credit risk classification model.

    The "Reject Option" Framework:
        Predictions with P(default) ∈ [REJECT_LOWER, REJECT_UPPER] are
        classified as UNCERTAIN and routed to Senior Auditor Review,
        rather than forced into a binary decision.

    Attributes:
        model_ (Optional[XGBClassifier]): Fitted XGBoost model.
        best_params_ (Optional[Dict]): Best hyperparameters found by Optuna.
        scale_pos_weight_ (Optional[float]): Class imbalance correction ratio.

    Example:
        >>> trainer = CreditRiskTrainer(n_trials=50)
        >>> trainer.train(X_train, y_train)
        >>> predictions = trainer.predict_with_reject_option(X_test)
        >>> trainer.save()
    """

    def __init__(
        self,
        n_trials: int = 50,
        reject_lower: float = REJECT_LOWER,
        reject_upper: float = REJECT_UPPER,
        artifact_dir: str = "models",
    ) -> None:
        """Initialise the CreditRiskTrainer.

        Args:
            n_trials: Number of Optuna hyperparameter search trials.
            reject_lower: Lower probability boundary for the reject zone.
            reject_upper: Upper probability boundary for the reject zone.
            artifact_dir: Directory to save serialised model artifacts.
        """
        self.n_trials = n_trials
        self.reject_lower = reject_lower
        self.reject_upper = reject_upper
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.model_: Optional[XGBClassifier] = None
        self.best_params_: Optional[Dict] = None
        self.scale_pos_weight_: Optional[float] = None

        logger.info(
            "CreditRiskTrainer initialised | n_trials=%d | reject_zone=[%.2f, %.2f]",
            n_trials, reject_lower, reject_upper,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, X: pd.DataFrame, y: pd.Series) -> "CreditRiskTrainer":
        """Run the full training pipeline: tune → fit → log results.

        Args:
            X: Feature matrix (numeric, no NaNs).
            y: Binary target Series (0=Fully Paid, 1=Charged Off).

        Returns:
            self: Enables method chaining.
        """
        logger.info("=== CreditRiskTrainer: training START | X.shape=%s ===", X.shape)

        self.scale_pos_weight_ = self._compute_scale_pos_weight(y)
        self.best_params_ = self._run_optuna(X, y)
        self.model_ = self._fit_final_model(X, y, self.best_params_)

        logger.info("=== CreditRiskTrainer: training COMPLETE ===")
        return self

    def predict_with_reject_option(self, X: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions enriched with uncertainty classification.

        Decision logic:
            - P(default) < reject_lower  → APPROVE (automated)
            - P(default) > reject_upper  → DECLINE (automated)
            - P(default) ∈ [lower, upper] → UNCERTAIN → Senior Auditor Review

        Args:
            X: Feature matrix for inference.

        Returns:
            pd.DataFrame: DataFrame with columns:
                - ``prob_default``: Raw probability of default.
                - ``decision``: One of 'APPROVE', 'DECLINE', 'AUDIT'.
                - ``is_uncertain``: Boolean flag for uncertain predictions.
        Raises:
            RuntimeError: If called before train().
        """
        self._assert_fitted()

        proba = self.model_.predict_proba(X)[:, 1]

        decisions = np.where(
            proba < self.reject_lower, "APPROVE",
            np.where(proba > self.reject_upper, "DECLINE", "AUDIT"),
        )
        is_uncertain = (proba >= self.reject_lower) & (proba <= self.reject_upper)

        result = pd.DataFrame({
            "prob_default": proba,
            "decision": decisions,
            "is_uncertain": is_uncertain,
        }, index=X.index)

        audit_rate = is_uncertain.mean() * 100
        logger.info(
            "Reject Option applied | APPROVE: %d | DECLINE: %d | AUDIT: %d (%.1f%%)",
            (decisions == "APPROVE").sum(),
            (decisions == "DECLINE").sum(),
            (decisions == "AUDIT").sum(),
            audit_rate,
        )
        return result

    def save(self, prefix: str = "credit_risk") -> Dict[str, str]:
        """Serialise model and metadata to disk via joblib.

        Args:
            prefix: Filename prefix for saved artifacts.

        Returns:
            Dict mapping artifact name → saved path.

        Raises:
            RuntimeError: If called before train().
        """
        self._assert_fitted()

        paths = {
            "model": str(self.artifact_dir / f"{prefix}_xgb.joblib"),
            "params": str(self.artifact_dir / f"{prefix}_params.joblib"),
            "config": str(self.artifact_dir / f"{prefix}_config.joblib"),
        }

        config = {
            "reject_lower": self.reject_lower,
            "reject_upper": self.reject_upper,
            "scale_pos_weight": self.scale_pos_weight_,
        }

        joblib.dump(self.model_, paths["model"])
        joblib.dump(self.best_params_, paths["params"])
        joblib.dump(config, paths["config"])

        for name, path in paths.items():
            logger.info("Saved %s → %s", name, path)

        return paths

    @classmethod
    def load(cls, artifact_dir: str = "models", prefix: str = "credit_risk") -> "CreditRiskTrainer":
        """Load a previously saved trainer from disk.

        Args:
            artifact_dir: Directory containing saved artifacts.
            prefix: Filename prefix used when saving.

        Returns:
            CreditRiskTrainer: Hydrated trainer instance.
        """
        artifact_dir = Path(artifact_dir)
        config = joblib.load(artifact_dir / f"{prefix}_config.joblib")

        trainer = cls(
            reject_lower=config["reject_lower"],
            reject_upper=config["reject_upper"],
        )
        trainer.model_ = joblib.load(artifact_dir / f"{prefix}_xgb.joblib")
        trainer.best_params_ = joblib.load(artifact_dir / f"{prefix}_params.joblib")
        trainer.scale_pos_weight_ = config["scale_pos_weight"]

        logger.info("CreditRiskTrainer loaded from %s", artifact_dir)
        return trainer

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_scale_pos_weight(self, y: pd.Series) -> float:
        """Compute XGBoost's scale_pos_weight to correct class imbalance.

        Formula: count(negatives) / count(positives)

        Args:
            y: Binary target Series.

        Returns:
            float: The scale_pos_weight ratio.
        """
        neg = (y == 0).sum()
        pos = (y == 1).sum()
        spw = neg / pos
        logger.info(
            "Class imbalance | Negatives: %d | Positives: %d | scale_pos_weight: %.2f",
            neg, pos, spw,
        )
        return spw

    def _run_optuna(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Execute Optuna Bayesian hyperparameter search.

        Optimises cross-validated AUC-ROC over n_trials trials using a
        StratifiedKFold CV to preserve class ratios in each fold.

        Args:
            X: Feature matrix.
            y: Target Series.

        Returns:
            Dict: Best hyperparameters found.
        """
        logger.info("Starting Optuna search | trials=%d …", self.n_trials)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "scale_pos_weight": self.scale_pos_weight_,
                "use_label_encoder": False,
                "eval_metric": "logloss",
                "random_state": RANDOM_STATE,
                "tree_method": "hist",
                "n_jobs": -1,
            }
            model = XGBClassifier(**params)
            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
            scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            return scores.mean()

        study = optuna.create_study(direction="maximize", study_name="credit_risk_xgb")
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        best = study.best_params
        logger.info(
            "Optuna complete | Best AUC-ROC: %.4f | Best params: %s",
            study.best_value, best,
        )
        return best

    def _fit_final_model(
        self, X: pd.DataFrame, y: pd.Series, params: Dict
    ) -> XGBClassifier:
        """Fit the final XGBoost model on the full training set.

        Args:
            X: Full training feature matrix.
            y: Full training target.
            params: Best hyperparameters from Optuna.

        Returns:
            XGBClassifier: Fitted model.
        """
        final_params = {
            **params,
            "scale_pos_weight": self.scale_pos_weight_,
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "random_state": RANDOM_STATE,
            "tree_method": "hist",
            "n_jobs": -1,
        }
        logger.info("Fitting final XGBoost model on full training set …")
        model = XGBClassifier(**final_params)
        model.fit(X, y, verbose=False)
        logger.info("Final model fitted | n_estimators=%d", model.n_estimators)
        return model

    def _assert_fitted(self) -> None:
        """Raise an error if the model has not yet been trained.

        Raises:
            RuntimeError: If model_ is None.
        """
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call train() first.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from data_ingestion import DataLoader
    from cleaning_preprocessing import FeatureEngineer
    from sklearn.model_selection import train_test_split

    data_path = sys.argv[1] if len(sys.argv) > 1 else "accepted_2007_to_2018Q4.csv"

    # Ingest
    loader = DataLoader(filepath=data_path)
    raw_df = loader.run()

    # Split
    train_df, test_df = train_test_split(
        raw_df, test_size=0.2, random_state=42, stratify=raw_df["default"]
    )

    # Engineer
    fe = FeatureEngineer(target_col="default")
    X_train, y_train = fe.fit_transform(train_df)
    X_test = fe.transform(test_df)
    y_test = test_df["default"].values

    # Train
    trainer = CreditRiskTrainer(n_trials=30)
    trainer.train(X_train, y_train)

    # Predict with reject option
    results = trainer.predict_with_reject_option(X_test)
    print("\nDecision distribution:")
    print(results["decision"].value_counts())

    # Save
    trainer.save()
    print("\nModel artifacts saved to ./models/")
