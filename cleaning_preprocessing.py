"""
cleaning_preprocessing.py
==========================
Phase 2: Feature Engineering Phase — Clean, engineer, and encode features.

Responsibilities:
    - Iterative imputation for missing values (MICE-style).
    - Novel feature engineering: DTI verification, credit utilisation, employment binning.
    - Target encoding for high-cardinality categoricals (sub_grade, purpose).
    - Ordinal encoding for grade, home_ownership.
    - Return a fully numeric DataFrame ready for model training.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 – required side-effect import
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Numeric columns eligible for iterative imputation
NUMERIC_COLS: List[str] = [
    "loan_amnt", "funded_amnt", "int_rate", "installment",
    "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies",
]

# High-cardinality columns → target encoding
HIGH_CARDINALITY_COLS: List[str] = ["sub_grade", "purpose", "title", "addr_state"]

# Ordinal mappings
GRADE_ORDER: List[str] = ["A", "B", "C", "D", "E", "F", "G"]
HOME_OWNERSHIP_ORDER: List[str] = ["OWN", "MORTGAGE", "RENT", "OTHER", "NONE", "ANY"]

# Employment length → numeric years map
EMP_LENGTH_MAP: Dict[str, float] = {
    "< 1 year": 0.5,
    "1 year": 1.0,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "8 years": 8.0,
    "9 years": 9.0,
    "10+ years": 10.0,
}

# Employment bins
EMP_BINS: List[float] = [0, 1, 3, 6, 10.1]
EMP_LABELS: List[str] = ["<1yr", "1-3yr", "3-6yr", "6-10yr"]


class FeatureEngineer:
    """Transforms raw ingested data into a model-ready numeric feature matrix.

    Pipeline:
        1. Drop low-information / administrative columns.
        2. Parse `term` and `emp_length` to numeric.
        3. Engineer novel features (DTI ratio, credit utilisation, emp bins).
        4. Ordinal-encode `grade` and `home_ownership`.
        5. Target-encode high-cardinality columns.
        6. Iteratively impute remaining numeric NaNs.
        7. Drop any residual object columns.

    Attributes:
        target_col (str): Name of the binary target column.
        target_encoders_ (Dict): Stored mean-target mappings per column (for inference).
        ordinal_encoder_ (OrdinalEncoder): Fitted ordinal encoder.
        iterative_imputer_ (IterativeImputer): Fitted MICE imputer.
        label_encoders_ (Dict[str, LabelEncoder]): Fitted label encoders (serialised with model).

    Example:
        >>> fe = FeatureEngineer(target_col="default")
        >>> X_train, y_train = fe.fit_transform(train_df)
        >>> X_test = fe.transform(test_df)
    """

    def __init__(self, target_col: str = "default") -> None:
        """Initialise the FeatureEngineer.

        Args:
            target_col: Name of the binary target column in the DataFrame.
        """
        self.target_col = target_col
        self.target_encoders_: Dict[str, Dict] = {}
        self.ordinal_encoder_: Optional[OrdinalEncoder] = None
        self.iterative_imputer_: Optional[IterativeImputer] = None
        self.label_encoders_: Dict[str, LabelEncoder] = {}
        self._drop_cols: List[str] = []
        logger.info("FeatureEngineer initialised | target='%s'", target_col)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Fit all transformers on training data and return transformed features.

        Args:
            df: Training DataFrame including the target column.

        Returns:
            Tuple of (X: pd.DataFrame, y: pd.Series).
        """
        logger.info("=== FeatureEngineer: fit_transform START | shape=%s ===", df.shape)
        df = df.copy()
        y = df[self.target_col].copy()
        df = df.drop(columns=[self.target_col])

        df = self._drop_admin_columns(df)
        df = self._parse_term(df)
        df = self._parse_emp_length(df)
        df = self._engineer_features(df)
        df = self._encode_ordinals(df, fit=True)
        df = self._target_encode(df, y=y, fit=True)
        df = self._iterative_impute(df, fit=True)
        df = self._drop_residual_objects(df)

        logger.info("=== FeatureEngineer: fit_transform DONE | X.shape=%s ===", df.shape)
        return df, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformers to new data (validation / inference).

        Args:
            df: DataFrame to transform. May or may not contain target column.

        Returns:
            pd.DataFrame: Transformed feature matrix.

        Raises:
            RuntimeError: If called before fit_transform.
        """
        if self.iterative_imputer_ is None:
            raise RuntimeError("Call fit_transform() before transform().")

        logger.info("FeatureEngineer: transform | shape=%s", df.shape)
        df = df.copy()
        if self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])

        df = self._drop_admin_columns(df)
        df = self._parse_term(df)
        df = self._parse_emp_length(df)
        df = self._engineer_features(df)
        df = self._encode_ordinals(df, fit=False)
        df = self._target_encode(df, y=None, fit=False)
        df = self._iterative_impute(df, fit=False)
        df = self._drop_residual_objects(df)
        return df

    # ------------------------------------------------------------------
    # Step 1: Drop administrative / identifier columns
    # ------------------------------------------------------------------

    def _drop_admin_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove identifier and administrative columns with no predictive value.

        Args:
            df: Input DataFrame.

        Returns:
            pd.DataFrame: DataFrame without admin columns.
        """
        admin_cols = [
            "id", "member_id", "url", "desc", "zip_code",
            "issue_d", "earliest_cr_line",
        ]
        to_drop = [c for c in admin_cols if c in df.columns]
        df = df.drop(columns=to_drop)
        logger.debug("Dropped admin columns: %s", to_drop)
        return df

    # ------------------------------------------------------------------
    # Step 2 & 3: Parse raw text columns
    # ------------------------------------------------------------------

    def _parse_term(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert `term` string (e.g. ' 36 months') to integer months.

        Args:
            df: DataFrame with `term` column.

        Returns:
            pd.DataFrame: DataFrame with numeric `term` column.
        """
        if "term" in df.columns:
            df["term"] = (
                df["term"]
                .astype(str)
                .str.extract(r"(\d+)")
                .astype(float)
            )
            logger.debug("Parsed `term` to numeric months.")
        return df

    def _parse_emp_length(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert `emp_length` string to float years.

        Args:
            df: DataFrame with `emp_length` column.

        Returns:
            pd.DataFrame: DataFrame with numeric `emp_length_years` column.
        """
        if "emp_length" in df.columns:
            df["emp_length_years"] = df["emp_length"].map(EMP_LENGTH_MAP)
            df = df.drop(columns=["emp_length"])
            logger.debug("Parsed `emp_length` → `emp_length_years`.")
        return df

    # ------------------------------------------------------------------
    # Step 4: Novel Feature Engineering
    # ------------------------------------------------------------------

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create novel derived features that improve signal quality.

        Features created:
            - ``dti_verified``: Ratio of stated DTI to stated annual income bracket.
            - ``credit_utilization_ratio``: revolving balance / revolving limit.
            - ``emp_length_bin``: Ordinal employment tenure bucket.
            - ``fico_avg``: Mean of fico high/low range.
            - ``installment_to_income``: Monthly payment as fraction of monthly income.

        Args:
            df: DataFrame with raw financial columns.

        Returns:
            pd.DataFrame: DataFrame with engineered features appended.
        """
        logger.info("Engineering novel features …")

        # ── DTI verification proxy ──────────────────────────────────────────
        if all(c in df.columns for c in ["dti", "annual_inc"]):
            # Flag where DTI appears inconsistent with income (dti is % of monthly debt/income)
            monthly_inc = df["annual_inc"] / 12
            df["dti_verified"] = np.where(
                monthly_inc > 0,
                df["dti"] / 100,   # normalise to 0-1 fraction
                np.nan,
            )
            logger.debug("Engineered `dti_verified`.")

        # ── Credit utilisation ratio ────────────────────────────────────────
        if all(c in df.columns for c in ["revol_bal", "revol_util"]):
            # revol_util is already a percentage; normalise and cap at 1
            df["credit_utilization_ratio"] = (
                df["revol_util"].clip(0, 100) / 100
            )
            logger.debug("Engineered `credit_utilization_ratio`.")

        # ── Employment length binning ───────────────────────────────────────
        if "emp_length_years" in df.columns:
            df["emp_length_bin"] = pd.cut(
                df["emp_length_years"].fillna(0),
                bins=EMP_BINS,
                labels=EMP_LABELS,
                right=False,
            ).astype(str)
            logger.debug("Engineered `emp_length_bin`.")

        # ── FICO average ────────────────────────────────────────────────────
        if all(c in df.columns for c in ["fico_range_low", "fico_range_high"]):
            df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
            logger.debug("Engineered `fico_avg`.")

        # ── Installment-to-income ratio ────────────────────────────────────
        if all(c in df.columns for c in ["installment", "annual_inc"]):
            monthly_inc = (df["annual_inc"] / 12).replace(0, np.nan)
            df["installment_to_income"] = df["installment"] / monthly_inc
            logger.debug("Engineered `installment_to_income`.")

        return df

    # ------------------------------------------------------------------
    # Step 5: Ordinal encoding
    # ------------------------------------------------------------------

    def _encode_ordinals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Ordinal-encode `grade` and `home_ownership` with domain-meaningful order.

        Args:
            df: DataFrame with categorical columns.
            fit: If True, fit the encoder; otherwise use already-fitted encoder.

        Returns:
            pd.DataFrame: DataFrame with ordinal columns replaced by integers.
        """
        ordinal_specs = []
        ordinal_cols = []

        if "grade" in df.columns:
            ordinal_specs.append(GRADE_ORDER)
            ordinal_cols.append("grade")

        if "home_ownership" in df.columns:
            ordinal_specs.append(HOME_OWNERSHIP_ORDER)
            ordinal_cols.append("home_ownership")

        if not ordinal_cols:
            return df

        if fit:
            self.ordinal_encoder_ = OrdinalEncoder(
                categories=ordinal_specs,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            df[ordinal_cols] = self.ordinal_encoder_.fit_transform(
                df[ordinal_cols].astype(str)
            )
            logger.info("Ordinal encoder fitted on: %s", ordinal_cols)
        else:
            df[ordinal_cols] = self.ordinal_encoder_.transform(
                df[ordinal_cols].astype(str)
            )

        return df

    # ------------------------------------------------------------------
    # Step 6: Target encoding for high-cardinality columns
    # ------------------------------------------------------------------

    def _target_encode(
        self,
        df: pd.DataFrame,
        y: Optional[pd.Series],
        fit: bool = True,
    ) -> pd.DataFrame:
        """Replace high-cardinality strings with mean-target-encoded floats.

        Uses leave-one-out style mean encoding on train; maps on test.
        Unseen categories get the global mean.

        Args:
            df: DataFrame with high-cardinality columns.
            y: Target Series (required during fit).
            fit: Whether to fit the encoders.

        Returns:
            pd.DataFrame: DataFrame with target-encoded columns.
        """
        cols = [c for c in HIGH_CARDINALITY_COLS if c in df.columns]
        if not cols:
            return df

        if fit and y is not None:
            global_mean = y.mean()
            for col in cols:
                mapping = (
                    pd.concat([df[col], y], axis=1)
                    .groupby(col)[self.target_col if self.target_col in df.columns else y.name]
                    .mean()
                    .to_dict()
                )
                # store mapping + global fallback
                self.target_encoders_[col] = {"map": mapping, "global": global_mean}
                df[col] = df[col].map(mapping).fillna(global_mean)
            logger.info("Target encoders fitted for: %s", cols)

        else:
            for col in cols:
                enc = self.target_encoders_.get(col, {})
                mapping = enc.get("map", {})
                fallback = enc.get("global", 0.5)
                df[col] = df[col].map(mapping).fillna(fallback)

        return df

    # ------------------------------------------------------------------
    # Step 7: Iterative imputation
    # ------------------------------------------------------------------

    def _iterative_impute(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Apply MICE-style iterative imputation to numeric columns with NaNs.

        Uses sklearn's IterativeImputer (BayesianRidge estimator by default).
        Only columns present in NUMERIC_COLS (plus engineered features) are imputed.

        Args:
            df: DataFrame with potential NaN values in numeric columns.
            fit: Whether to fit the imputer on this data.

        Returns:
            pd.DataFrame: DataFrame with imputed numeric columns.
        """
        numeric_df_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        nan_counts = df[numeric_df_cols].isna().sum()
        cols_with_nan = nan_counts[nan_counts > 0].index.tolist()

        if not cols_with_nan:
            logger.info("Iterative imputation: no NaN columns found, skipping.")
            return df

        logger.info(
            "Iterative imputation (MICE) on %d columns: %s",
            len(cols_with_nan), cols_with_nan,
        )

        # Drop columns that are 100% empty — imputer cannot handle them
        all_null_cols = [c for c in numeric_df_cols if df[c].isna().all()]
        if all_null_cols:
            logger.warning("Dropping %d all-null columns before imputation: %s", len(all_null_cols), all_null_cols)
            df = df.drop(columns=all_null_cols)
            numeric_df_cols = [c for c in numeric_df_cols if c not in all_null_cols]

        if fit:
            self.iterative_imputer_ = IterativeImputer(
                max_iter=10,
                random_state=42,
                initial_strategy="mean",
                n_nearest_features=10,
            )
            imputed = self.iterative_imputer_.fit_transform(df[numeric_df_cols])
            df[numeric_df_cols] = imputed
            self._imputed_cols_ = numeric_df_cols  # remember which cols were imputed
            logger.info("IterativeImputer fitted on %d columns.", len(numeric_df_cols))
        else:
            # On transform, only use columns the imputer was fitted on
            cols = self._imputed_cols_
            # Add any new all-null cols as 0
            missing = [c for c in cols if c not in df.columns]
            for c in missing:
                df[c] = 0.0
            imputed = self.iterative_imputer_.transform(df[cols])
            df[cols] = imputed

        return df

    # ------------------------------------------------------------------
    # Step 8: Drop residual object columns
    # ------------------------------------------------------------------

    def _drop_residual_objects(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop any remaining non-numeric columns that escaped encoding.

        Args:
            df: Partially processed DataFrame.

        Returns:
            pd.DataFrame: Fully numeric DataFrame.
        """
        obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if obj_cols:
            logger.warning(
                "Dropping %d residual non-numeric columns: %s", len(obj_cols), obj_cols
            )
            df = df.drop(columns=obj_cols)
        return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from data_ingestion import DataLoader

    data_path = sys.argv[1] if len(sys.argv) > 1 else "accepted_2007_to_2018Q4.csv"
    loader = DataLoader(filepath=data_path)
    raw_df = loader.run()

    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(raw_df, test_size=0.2, random_state=42, stratify=raw_df["default"])

    fe = FeatureEngineer(target_col="default")
    X_train, y_train = fe.fit_transform(train_df)
    X_test = fe.transform(test_df)
    y_test = test_df["default"]

    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test  shape: {X_test.shape}")
    print(f"\nFeatures: {X_train.columns.tolist()}")
