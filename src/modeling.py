import logging

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

FEATURE_COLS = ["ship_type", "avg_speed_knots", "technical_efficiency_value"]
TARGET_COL = "fuel_burn_mt_per_hour"


def train_and_evaluate_models(df: pd.DataFrame) -> dict: # Compare Linear Regression vs. Random Forest on hourly fuel burn prediction.
    ml_df = df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
    logger.info("Prepared ML dataset: %d vessels", len(ml_df))

    X = pd.get_dummies(ml_df[FEATURE_COLS], columns=["ship_type"], drop_first=True)
    y = pd.to_numeric(ml_df[TARGET_COL], errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = root_mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        results[name] = {
            "rmse": round(rmse, 3),
            "mae": round(mae, 3),
            "r2": round(r2, 3),
        }
        logger.info("%s -> RMSE: %.3f | MAE: %.3f | R2: %.3f", name, rmse, mae, r2)

    rf_model = models["Random Forest"]
    importances = (
        pd.Series(rf_model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(5)
        .round(3)
    )
    logger.info("Top 5 feature importances:\n%s", importances.to_string())

    return {"metrics": results, "top_features": importances.to_dict()}
