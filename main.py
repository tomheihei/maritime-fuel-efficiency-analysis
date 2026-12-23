import logging

from src.data_loader import load_raw_mrv_data
from src.features import add_maritime_features, filter_physical_anomalies
from src.modeling import train_and_evaluate_models
from src.preprocessing import clean_mrv_data, save_processed_data
from src.visualization import (
    plot_container_speed_vs_fuel,
    plot_fleet_co2_concentration,
    plot_fuel_efficiency_by_ship_type,
)


def main() -> (
    None
):  # Run data loading, cleaning, feature engineering, plotting, and modeling
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    raw_df = load_raw_mrv_data()

    cleaned_df = clean_mrv_data(raw_df)
    save_processed_data(cleaned_df)

    featured_df = add_maritime_features(cleaned_df)
    final_df = filter_physical_anomalies(featured_df)

    plot_fuel_efficiency_by_ship_type(final_df)
    plot_container_speed_vs_fuel(final_df)
    plot_fleet_co2_concentration(final_df)

    train_and_evaluate_models(final_df)


if __name__ == "__main__":
    main()
