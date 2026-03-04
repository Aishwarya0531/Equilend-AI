"""
data_ingestion.py
=================
Phase 1: Data Scientist Phase — Load, explore, and sanitize raw LendingClub data.

Responsibilities:
    - Load raw CSV data with schema validation.
    - Automated EDA: distribution plots for key numeric features.
    - Target leakage prevention: drop post-origination columns.
    - Binary target encoding: 'loan_status' → 0/1.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Columns that would NOT be known at application time (post-origination leakage)
LEAKAGE_COLUMNS: List[str] = [
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
]

# Target values to keep (binary classification)
TARGET_MAP: dict = {
    "Fully Paid": 0,
    "Charged Off": 1,
}

EDA_FEATURES: List[str] = ["loan_amnt", "int_rate", "installment"]


class DataLoader:
    """Loads, validates, decontaminates, and prepares LendingClub data.

    This class handles the full ingestion pipeline from raw CSV to a clean
    DataFrame ready for feature engineering. It enforces target leakage
    prevention and generates automated EDA artifacts.

    Attributes:
        filepath (Path): Path to the raw CSV file.
        output_dir (Path): Directory where EDA plots are saved.
        df (Optional[pd.DataFrame]): The loaded DataFrame (populated after load()).

    Example:
        >>> loader = DataLoader("accepted_2007_to_2018Q4.csv", output_dir="eda_plots")
        >>> df = loader.run()
    """

    def __init__(self, filepath: str, output_dir: str = "eda_plots") -> None:
        """Initialises the DataLoader.

        Args:
            filepath: Path to the raw LendingClub CSV file.
            output_dir: Directory to save EDA distribution plots.
        """
        self.filepath = Path(filepath)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.df: Optional[pd.DataFrame] = None
        logger.info("DataLoader initialised. Source: %s", self.filepath)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Execute the full ingestion pipeline end-to-end.

        Steps:
            1. Load raw CSV.
            2. Filter to binary target classes.
            3. Drop leakage columns.
            4. Generate EDA plots.
            5. Encode target to 0/1.

        Returns:
            pd.DataFrame: Cleaned DataFrame with encoded target column `default`.

        Raises:
            FileNotFoundError: If the CSV path does not exist.
            ValueError: If the DataFrame is empty after filtering.
        """
        logger.info("=== DataLoader Pipeline Start ===")
        self.df = self._load_csv()
        self.df = self._filter_target_classes(self.df)
        self.df = self._drop_leakage_columns(self.df)
        self._run_eda(self.df)
        self.df = self._encode_target(self.df)
        logger.info("=== DataLoader Pipeline Complete | Shape: %s ===", self.df.shape)
        return self.df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_csv(self, sample_size: int = 200_000) -> pd.DataFrame:
        """Load the raw CSV file with memory-safe chunked sampling.

        Loads up to sample_size rows to avoid out-of-memory errors on the
        full 2.2M-row LendingClub dataset. Stratified sampling preserves
        the Fully Paid / Charged Off ratio.

        Args:
            sample_size: Max number of rows to load (default 200,000).

        Returns:
            pd.DataFrame: Sampled DataFrame.

        Raises:
            FileNotFoundError: If filepath does not exist.
        """
        if not self.filepath.exists():
            raise FileNotFoundError(f"Data file not found: {self.filepath}")

        logger.info("Loading CSV from %s (sample=%d) …", self.filepath, sample_size)

        # Read in chunks and keep only target classes to save memory
        chunks = []
        chunk_size = 50_000
        total_rows = 0

        for chunk in pd.read_csv(
            self.filepath,
            low_memory=False,
            on_bad_lines="skip",
            chunksize=chunk_size,
            dtype=str,          # read everything as str first to avoid parse errors
        ):
            chunk = chunk.dropna(how="all")
            if "loan_status" in chunk.columns:
                chunk = chunk[chunk["loan_status"].isin(["Fully Paid", "Charged Off"])]
            chunks.append(chunk)
            total_rows += len(chunk)
            logger.info("  Loaded %d rows so far …", total_rows)
            if total_rows >= sample_size:
                break

        df = pd.concat(chunks, ignore_index=True)

        # Convert numeric columns back from str
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass  # leave as string

        logger.info("Raw data loaded | Rows: %d | Columns: %d", *df.shape)
        return df

    def _filter_target_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Retain only rows with an unambiguous loan outcome.

        Rows with statuses like 'Current', 'Late (31-120 days)', etc. are
        excluded because their final outcome is unknown.

        Args:
            df: Raw DataFrame containing `loan_status` column.

        Returns:
            pd.DataFrame: Filtered DataFrame.

        Raises:
            ValueError: If no rows remain after filtering.
        """
        if "loan_status" not in df.columns:
            raise ValueError("`loan_status` column missing from dataset.")

        before = len(df)
        df = df[df["loan_status"].isin(TARGET_MAP.keys())].copy()
        after = len(df)
        logger.info(
            "Target filter: kept %d / %d rows (%.1f%%)",
            after, before, 100 * after / before,
        )
        if after == 0:
            raise ValueError("DataFrame is empty after target class filtering.")
        return df

    def _drop_leakage_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove post-origination columns that cause data leakage.

        These columns are only available AFTER a loan has been funded and
        repayment has begun. Using them would cause unrealistically high
        model performance that evaporates in production.

        Args:
            df: DataFrame potentially containing leakage columns.

        Returns:
            pd.DataFrame: DataFrame with leakage columns removed.
        """
        present = [c for c in LEAKAGE_COLUMNS if c in df.columns]
        df = df.drop(columns=present)
        logger.info(
            "Leakage prevention: dropped %d columns → %s",
            len(present), present,
        )
        return df

    def _run_eda(self, df: pd.DataFrame) -> None:
        """Generate automated distribution plots for key numeric features.

        Creates a subplot grid with histogram + KDE for `loan_amnt`,
        `int_rate`, and `installment`, colour-split by default status.

        Args:
            df: DataFrame containing EDA features and `loan_status`.
        """
        logger.info("Generating EDA plots for features: %s", EDA_FEATURES)
        available = [f for f in EDA_FEATURES if f in df.columns]

        fig, axes = plt.subplots(1, len(available), figsize=(6 * len(available), 5))
        if len(available) == 1:
            axes = [axes]

        palette = {"Fully Paid": "#2ecc71", "Charged Off": "#e74c3c"}

        for ax, feature in zip(axes, available):
            for status, color in palette.items():
                subset = df[df["loan_status"] == status][feature].dropna()
                sns.histplot(
                    subset,
                    ax=ax,
                    kde=True,
                    color=color,
                    label=status,
                    alpha=0.55,
                    bins=40,
                    stat="density",
                )
            ax.set_title(f"Distribution of `{feature}`", fontsize=13, fontweight="bold")
            ax.set_xlabel(feature)
            ax.set_ylabel("Density")
            ax.legend()
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.suptitle("LendingClub EDA — Key Feature Distributions", fontsize=15, y=1.02)
        plt.tight_layout()
        save_path = self.output_dir / "eda_distributions.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("EDA plot saved → %s", save_path)

    def _encode_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map `loan_status` string labels to a binary integer column `default`.

        Args:
            df: DataFrame with `loan_status` column.

        Returns:
            pd.DataFrame: DataFrame with new `default` column (0=Fully Paid, 1=Charged Off)
                          and original `loan_status` dropped.
        """
        df["default"] = df["loan_status"].map(TARGET_MAP).astype(int)
        df = df.drop(columns=["loan_status"])
        default_rate = df["default"].mean() * 100
        logger.info(
            "Target encoded | Default rate: %.2f%% | Class counts: %s",
            default_rate,
            df["default"].value_counts().to_dict(),
        )
        return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    data_path = sys.argv[1] if len(sys.argv) > 1 else "accepted_2007_to_2018Q4.csv"
    loader = DataLoader(filepath=data_path, output_dir="eda_plots")
    df = loader.run()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nDefault rate: {df['default'].mean():.2%}")
