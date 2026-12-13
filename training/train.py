import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

FEATURES = [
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
        df = pd.read_sql_query(query, conn)
    return df


def train(output_path: str | None = None, metrics_path: str | None = None) -> dict:
    df = load_data()
    if len(df) < 100:
        raise ValueError(f"Not enough rows to train: {len(df)}")

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_FEATURES,
            ),
            ("num", "passthrough", NUM_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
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

    pipeline.fit(X_train, y_train)
    preds = np.clip(pipeline.predict(X_test), 0, None)

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))

    out_file = Path(output_path or os.getenv("MODEL_OUTPUT_PATH", "models/model.joblib"))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_file)

    metrics = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "model_path": str(out_file),
    }

    if metrics_path:
        m_file = Path(metrics_path)
        m_file.parent.mkdir(parents=True, exist_ok=True)
        m_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Training completed | MAE={metrics['mae']} | RMSE={metrics['rmse']} | saved={out_file}")
    return metrics


if __name__ == "__main__":
    train()
