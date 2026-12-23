# Maritime Fuel Efficiency & CO₂ Emissions Analysis (EU MRV 2025)

An end-to-end Python data engineering and machine learning pipeline analyzing real-world fuel efficiency, slow-steaming behavior, and CO₂ emission patterns across **17,614 merchant vessels** from the official 2025 EU MRV (Monitoring, Reporting and Verification) dataset.

## Key Findings

1. **Fuel Intensity Varies Significantly by Vessel Class**
   * Container ships record the highest median fuel intensity (**176.1 kg/nm**), burning **5.2x more fuel per nautical mile** than general cargo ships (**34.0 kg/nm**).
   * A non-parametric Kruskal-Wallis test confirms these differences across top vessel classes are statistically significant ($p < 0.001$).

   ![Fuel Efficiency by Ship Type](reports/figures/01_fuel_efficiency_by_ship_type.png)

2. **Empirical Validation of Slow Steaming**
   * Across 2,234 container ships, hourly fuel burn scales non-linearly with average speed ($\text{Fuel} \propto \text{Speed}^{2.18}$, $R^2 = 0.59$).
   * Based on the empirical curve, reducing average speed from **16 knots to 13 knots** cuts hourly fuel burn by **~36.4%** and fuel per nautical mile by **~21.7%**.

   ![Container Ship Speed vs Fuel Burn](reports/figures/02_container_speed_vs_fuel_burn.png)

3. **High Concentration of Fleet Emissions**
   * Container ships alone generate **34.2%** of total fleet CO₂ emissions.
   * The **top 10% highest-emitting vessels** account for **44.7%** of total CO₂ emissions, highlighting priority targets for EU ETS decarbonization efforts.

   ![Fleet CO2 Concentration](reports/figures/03_fleet_co2_concentration.png)

## Fuel Burn Prediction Results

To predict hourly fuel consumption (`fuel_burn_mt_per_hour`) using vessel type, average speed, and design technical efficiency (EEDI/EEXI/EIV) across 14,252 vessels (80/20 train-test split):

| Model | RMSE (MT/hr) | MAE (MT/hr) | $R^2$ |
| :--- | :---: | :---: | :---: |
| Linear Regression (Baseline) | 0.672 | 0.415 | 0.637 |
| **Random Forest Regressor** | **0.532** | **0.241** | **0.772** |

* Switching from a linear baseline to a non-linear Random Forest reduces RMSE by **20.8%**.
* **Top Predictive Features:** `avg_speed_knots` (**55.0%**) and `technical_efficiency_value` (**27.0%**), aligning directly with marine propulsion physics.

## Pipeline & Engineering Highlights

* **Real-World Data Cleaning (`src/preprocessing.py`):** Handles 2,113 `"Division by zero!"` strings via safe numeric coercion, removes non-positive/duplicate IMO records (17,614 → 15,495 vessels), and exports typed Parquet storage.
* **Maritime Feature Engineering (`src/features.py`):** Derives implied distance, average speed (knots), hourly fuel burn (MT/hr), and empirical CO₂ emission factors (median **3.14**, matching standard HFO/MGO fuel chemistry), then filters 328 physical anomalies (remaining: **15,167 vessels**).
* **Automated Testing (`tests/test_preprocessing.py`):** Unit tests built with `pytest` to verify dirty-string handling, IMO deduplication, formula accuracy, and anomaly bounds.

## Project Structure

```text
maritime-fuel-efficiency-analysis/
├── data/
│   ├── raw/                  # Place EMSA EU MRV Excel file here (ignored by git)
│   └── processed/            # Cleaned Parquet output
├── reports/
│   └── figures/              # Generated PNG charts
├── src/
│   ├── config.py             # Centralized pathlib paths and schema constants
│   ├── data_loader.py        # Raw Excel ingestion with file validation
│   ├── preprocessing.py      # Type coercion, deduplication, and Parquet export
│   ├── features.py           # Maritime KPI derivation and physical anomaly filtering
│   ├── visualization.py      # Automated chart generation with statistical testing
│   └── modeling.py           # Linear vs. Random Forest training and evaluation
├── tests/
│   └── test_preprocessing.py # pytest unit tests
├── main.py                   # One-command pipeline entry point
└── requirements.txt
```

## How to Run

1. **Clone the repository and set up the virtual environment:**
   ```bash
   git clone https://github.com/tomheihei/maritime-fuel-efficiency-analysis.git
   cd maritime-fuel-efficiency-analysis
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Download the raw dataset:**
   Download the 2025 EU MRV CO₂ Emission Report Excel file from the [EMSA THETIS-MRV Public Portal](https://mrv.emsa.europa.eu/#public/emission-report) and place it inside `data/raw/`.

3. **Run unit tests and execute the full pipeline:**
   ```bash
   python -m pytest -v
   python main.py
   ```