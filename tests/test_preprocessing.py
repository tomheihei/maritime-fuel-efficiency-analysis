import pandas as pd
import pytest

from src.features import add_maritime_features, filter_physical_anomalies
from src.preprocessing import clean_mrv_data


def _make_raw_row(
    **overrides,
) -> dict:  # Helper to create one valid raw EU MRV row, with optional field overrides.
    row = {
        "IMO Number": 1000001,
        "Name": "TEST VESSEL",
        "Ship type": "Container ship",
        "Technical efficiency": "EEXI (3.49 gCO₂/t·nm)",
        "Total fuel consumption [m tonnes]": 100.0,
        "Total CO₂ emissions [m tonnes]": 311.4,
        "Time spent at sea [hours]": 100.0,
        "Fuel consumption per distance [kg / n mile]": 100.0,
        "CO₂ emissions per distance [kg CO₂ / n mile]": 311.4,
    }
    row.update(overrides)
    return row


# Test 1 clean_mrv_data() should drop rows with invalid strings or non-positive numeric values
def test_clean_mrv_data_drops_invalid_strings_and_non_positive():
    raw_df = pd.DataFrame(
        [
            _make_raw_row(**{"IMO Number": 1000001}),
            _make_raw_row(
                **{
                    "IMO Number": 1000002,
                    "Fuel consumption per distance [kg / n mile]": "Division by zero!",
                }
            ),
            _make_raw_row(
                **{
                    "IMO Number": 1000003,
                    "Total fuel consumption [m tonnes]": 0.0,
                }
            ),
        ]
    )

    result = clean_mrv_data(raw_df)

    assert len(result) == 1
    assert result["imo_number"].iloc[0] == 1000001


# Test 2 clean_mrv_data() should deduplicate rows with the same IMO Number
def test_clean_mrv_data_deduplicates_imo():
    raw_df = pd.DataFrame(
        [
            _make_raw_row(**{"IMO Number": 1000001}),
            _make_raw_row(**{"IMO Number": 1000001}),
        ]
    )

    result = clean_mrv_data(raw_df)

    assert len(result) == 1
    assert result["imo_number"].iloc[0] == 1000001


# Test 3 test correctly calculate implied distance, average speed, fuel burn rate, and CO₂ emission factor
def test_add_maritime_features_calculations():
    cleaned_df = pd.DataFrame(
        [
            {
                "imo_number": 1000001,
                "vessel_name": "TEST VESSEL",
                "ship_type": "Container ship",
                "technical_efficiency": "EEXI (3.49 gCO₂/t·nm)",
                "total_fuel_mt": 10.0,
                "total_co2_mt": 31.14,
                "time_at_sea_hours": 10.0,
                "fuel_per_nm_kg": 100.0,
                "co2_per_nm_kg": 311.4,
            }
        ]
    )

    result = add_maritime_features(cleaned_df)

    assert result["implied_distance_nm"].iloc[0] == pytest.approx(100.0)
    assert result["avg_speed_knots"].iloc[0] == pytest.approx(10.0)
    assert result["fuel_burn_mt_per_hour"].iloc[0] == pytest.approx(1.0)
    assert result["co2_emission_factor"].iloc[0] == pytest.approx(3.114)
    assert result["technical_efficiency_type"].iloc[0] == "EEXI"
    assert result["technical_efficiency_value"].iloc[0] == pytest.approx(3.49)


# Test 4 filter_physical_anomalies() should remove unrealistic vessels
def test_filter_physical_anomalies_removes_unrealistic_vessels():
    featured_df = pd.DataFrame(
        [
            {
                "imo_number": 1,
                "avg_speed_knots": 12.0,
                "co2_emission_factor": 3.14,
                "time_at_sea_hours": 2000.0,
            },
            {
                "imo_number": 2,
                "avg_speed_knots": 50.0,
                "co2_emission_factor": 3.14,
                "time_at_sea_hours": 2000.0,
            },
            {
                "imo_number": 3,
                "avg_speed_knots": 12.0,
                "co2_emission_factor": 0.5,
                "time_at_sea_hours": 2000.0,
            },
        ]
    )

    result = filter_physical_anomalies(featured_df)

    assert len(result) == 1

    assert result["imo_number"].iloc[0] == 1
