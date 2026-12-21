import logging
from pathlib import Path

import pandas as pd

from src.config import CORE_COLUMNS, PROCESSED_DATA_FILE

logger = logging.getLogger(
    __name__
)  # use logger instead of logging directly to allow for better control over logging configuration and output


def clean_mrv_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = (
        df[list(CORE_COLUMNS.keys())].rename(columns=CORE_COLUMNS).copy()
    )  # use keys and return list to df, if can not find key, will raise KeyError
    col = [
        "total_fuel_mt",
        "total_co2_mt",
        "time_at_sea_hours",
        "fuel_per_nm_kg",
        "co2_per_nm_kg",
    ]
    for c in col:
        cleaned[c] = pd.to_numeric(
            cleaned[c], errors="coerce"
        )  # convert to numeric, coercing errors to NaN
    valid_mask = (cleaned[col] > 0).all(axis=1)
    cleaned = cleaned[
        valid_mask
    ].copy()  # NaN > 0 will be False, so drop rows with NaN or negative values
    cleaned = cleaned.drop_duplicates(
        subset=["imo_number"]
    )  # drop duplicates based on imo_number
    cleaned["ship_type"] = cleaned["ship_type"].astype(
        "category"
    )  # convert ship_type to category dtype for memory efficiency and faster operations
    logger.info("Original MRV data: %d rows, %d columns", df.shape[0], df.shape[1])
    logger.info(
        "Dropped %d rows with invalid or missing numeric values",
        len(df) - len(cleaned),
    )
    logger.info(
        "Cleaned MRV data: %d rows, %d columns", cleaned.shape[0], cleaned.shape[1]
    )  # log the original, number of dropped rows, and the cleaned data shape for transparency and debugging purposes
    return cleaned


def save_processed_data(df: pd.DataFrame, filepath: Path = PROCESSED_DATA_FILE) -> None:
    filepath.parent.mkdir(
        parents=True, exist_ok=True
    )  # ensure the parent directory exists before saving the file
    df.to_parquet(
        filepath, index=False
    )  # save the cleaned DataFrame to a Parquet file for efficient storage and retrieval
    logger.info("Processed data saved to %s", filepath)
