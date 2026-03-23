"""Data loading and validation for the fraud detection pipeline."""

import logging
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "timestamp",
    "hour_of_day",
    "sending_address",
    "receiving_address",
    "amount",
    "transaction_type",
    "location_region",
    "ip_prefix",
    "login_frequency",
    "session_duration",
    "purchase_pattern",
    "age_group",
    "risk_score",
    "anomaly",
]


def load_config(config_path: str = "config/default.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(path: str) -> pd.DataFrame:
    """Load the fraud dataset from CSV and validate its schema.

    Args:
        path: Path to the CSV file.

    Returns:
        Validated DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), path)

    _validate_schema(df)
    _log_stats(df)

    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Check that all expected columns are present."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    logger.info("Schema validation passed — all %d expected columns present", len(EXPECTED_COLUMNS))


def _log_stats(df: pd.DataFrame) -> None:
    """Log basic dataset statistics."""
    missing_counts = df.isnull().sum()
    has_missing = missing_counts[missing_counts > 0]

    if len(has_missing) > 0:
        logger.warning("Missing values detected:\n%s", has_missing.to_string())
    else:
        logger.info("No missing values detected")

    n_duplicates = df.duplicated().sum()
    if n_duplicates > 0:
        logger.warning("%d duplicate rows detected", n_duplicates)
    else:
        logger.info("No duplicate rows detected")

    if "anomaly" in df.columns:
        dist = df["anomaly"].value_counts()
        pct = df["anomaly"].value_counts(normalize=True).mul(100).round(1)
        summary = pd.DataFrame({"count": dist, "pct": pct})
        logger.info("Target distribution:\n%s", summary.to_string())
