import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ALL_FEATURES = [
    "category_slug",
    "brand",
    "min_price",
    "price_ratio_to_cat",
    "rating",
    "reviews_count",
    "reviews_gain_prev_7d",
]
CAT_FEATURES = ["category_slug", "brand"]
NUM_FEATURES = [
    "min_price",
    "price_ratio_to_cat",
    "rating",
    "reviews_count",
    "reviews_gain_prev_7d",
]
TARGET = "target_reviews_gain_7d"


def get_conn():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "kaspi_analytics"),
        user=os.getenv("POSTGRES_USER", "daniyar"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def load_data() -> pd.DataFrame:
    query = """
        SELECT
            snapshot_date,
            category_slug,
            brand,
            min_price::float8 AS min_price,
            COALESCE(price_ratio_to_cat, 1.0)::float8 AS price_ratio_to_cat,
            rating::float8 AS rating,
            reviews_count::int AS reviews_count,
            reviews_gain_prev_7d::int AS reviews_gain_prev_7d,
            target_reviews_gain_7d::float8 AS target_reviews_gain_7d
        FROM public.kaspi_niche_train_sample
        WHERE target_reviews_gain_7d IS NOT NULL
        ORDER BY snapshot_date ASC
    """
    with get_conn() as conn:
        return pd.read_sql_query(query, conn)


def evaluate_models(df: pd.DataFrame, features: list[str]) -> dict:
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train, y_train = train_df[features], train_df[TARGET]
    X_test, y_test = test_df[features], test_df[TARGET]

    cat_cols = [c for c in CAT_FEATURES if c in features]
    num_cols = [c for c in NUM_FEATURES if c in features]

    ridge_prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
        ]
    )
    ridge_pipe = Pipeline([("prep", ridge_prep), ("model", Ridge(alpha=1.0))])
    ridge_pipe.fit(X_train, y_train)
    ridge_preds = np.clip(ridge_pipe.predict(X_test), 0, None)

    hgb_prep = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ]
    )
    hgb_pipe = Pipeline(
        [
            ("prep", hgb_prep),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.05,
                    max_depth=6,
                    random_state=42,
                ),
            ),
        ]
    )
    hgb_pipe.fit(X_train, y_train)
    hgb_preds = np.clip(hgb_pipe.predict(X_test), 0, None)

    return {
        "ridge": {
            "mae": round(float(mean_absolute_error(y_test, ridge_preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, ridge_preds)), 4),
        },
        "hist_gb": {
            "mae": round(float(mean_absolute_error(y_test, hgb_preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, hgb_preds)), 4),
            "pipeline": hgb_pipe,
            "rows_total": int(len(df)),
            "rows_train": int(len(train_df)),
            "rows_test": int(len(test_df)),
        },
    }


def train(output_path: str | None = None, metrics_path: str | None = None) -> dict:
    df = load_data()
    if len(df) < 100:
        raise ValueError(f"Not enough rows to train: {len(df)}")

    res_all = evaluate_models(df, ALL_FEATURES)
    features_no_ratio = [f for f in ALL_FEATURES if f != "price_ratio_to_cat"]
    res_no_ratio = evaluate_models(df, features_no_ratio)

    print(f"Baseline Ridge -> MAE={res_all['ridge']['mae']}, RMSE={res_all['ridge']['rmse']}")
    print(
        f"HistGB (all features) -> MAE={res_all['hist_gb']['mae']}, RMSE={res_all['hist_gb']['rmse']}"
    )
    print(
        f"HistGB (without price_ratio_to_cat) -> "
        f"MAE={res_no_ratio['hist_gb']['mae']}, RMSE={res_no_ratio['hist_gb']['rmse']}"
    )

    out_file = Path(output_path or os.getenv("MODEL_OUTPUT_PATH", "models/model.joblib"))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(res_all["hist_gb"]["pipeline"], out_file)

    metrics = {
        "rows_total": res_all["hist_gb"]["rows_total"],
        "rows_train": res_all["hist_gb"]["rows_train"],
        "rows_test": res_all["hist_gb"]["rows_test"],
        "mae": res_all["hist_gb"]["mae"],
        "rmse": res_all["hist_gb"]["rmse"],
        "mae_without_price_ratio_to_cat": res_no_ratio["hist_gb"]["mae"],
        "rmse_without_price_ratio_to_cat": res_no_ratio["hist_gb"]["rmse"],
        "ridge_mae": res_all["ridge"]["mae"],
        "ridge_rmse": res_all["ridge"]["rmse"],
        "model_path": str(out_file),
    }

    if metrics_path:
        m_file = Path(metrics_path)
        m_file.parent.mkdir(parents=True, exist_ok=True)
        m_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    train()
