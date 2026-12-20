"""Centralized configuration for file paths and dataset constants."""

from pathlib import Path

# Automatically resolve the project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Directory paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Input & output files
RAW_MRV_FILE = RAW_DATA_DIR / "2025-v116-19122026-EU MRV Publication of information.xlsx"
MRV_SHEET_NAME = "2025 Full ERs"
MRV_HEADER_ROW = 2  # Skip first 2 metadata/blank rows in EMSA EU MRV export
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "cleaned_eu_mrv_2025.parquet"

# Core raw columns to retain for fuel efficiency & emissions analysis
CORE_COLUMNS = {
    "IMO Number": "imo_number",
    "Name": "vessel_name",
    "Ship type": "ship_type",
    "Technical efficiency": "technical_efficiency",
    "Total fuel consumption [m tonnes]": "total_fuel_mt",
    "Total CO₂ emissions [m tonnes]": "total_co2_mt",
    "Time spent at sea [hours]": "time_at_sea_hours",
    "Fuel consumption per distance [kg / n mile]": "fuel_per_nm_kg",
    "CO₂ emissions per distance [kg CO₂ / n mile]": "co2_per_nm_kg",
}