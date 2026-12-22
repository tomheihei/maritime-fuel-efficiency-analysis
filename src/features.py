import logging

import pandas as pd

logger = logging.getLogger(__name__)


def add_maritime_features(
    df: pd.DataFrame,
) -> pd.DataFrame:  # calculate additional features for data analysis
    features = df.copy()
    features["implied_distance_nm"] = (
        (features["total_fuel_mt"] * 1000) / features["fuel_per_nm_kg"]
    )
    features["avg_speed_knots"] = (
        features["implied_distance_nm"] / features["time_at_sea_hours"]
    )
    features["fuel_burn_mt_per_hour"] = (
        features["total_fuel_mt"] / features["time_at_sea_hours"]
    )
    features["co2_emission_factor"] = (
        features["total_co2_mt"] / features["total_fuel_mt"]
    )
    extracted = (
        features["technical_efficiency"]
        .astype(str)
        .str.extract(r"(EEDI|EEXI|EIV)\s*\(\s*([\d.]+)")
    )  # extract technical efficiency type and value using regex
    features["technical_efficiency_type"] = extracted[0]
    features["technical_efficiency_value"] = pd.to_numeric(extracted[1], errors="coerce")
    return features


def filter_physical_anomalies(
    df: pd.DataFrame,
) -> pd.DataFrame:  # flier detection and removal of physical anomalies in the data
    filtered = df.copy()
    valid_mask = ((filtered["avg_speed_knots"].between(
        3.0, 30.0
    )) & (filtered["co2_emission_factor"].between(
        2.0, 3.5
    )) & (filtered["time_at_sea_hours"] <= 8784))
    filtered = filtered[valid_mask]
    logger.info(
        "Original data: %d rows, %d columns", df.shape[0], df.shape[1]
    )
    logger.info(
        "Filtered out physical anomalies: %d rows removed", len(df) - len(filtered)
    )
    logger.info(
        "Filtered data: %d rows, %d columns", filtered.shape[0], filtered.shape[1]
    )
    return filtered
