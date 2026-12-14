import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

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

RF_PARAM_GRID = [
    {"n_estimators": 50, "max_depth": 8},
    {"n_estimators": 100, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 10},
    {"n_estimators": 200, "max_depth": 14},
]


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


def _build_preprocessor(features: list[str], use_onehot: bool) -> ColumnTransformer:
    cat_cols = [c for c in CAT_FEATURES if c in features]
    num_cols = [c for c in NUM_FEATURES if c in features]

    cat_encoder = (
        OneHotEncoder(handle_unknown="ignore")
        if use_onehot
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    num_pipe = (
        Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        if use_onehot
        else "passthrough"
    )
    return ColumnTransformer(
        transformers=[
            ("cat", cat_encoder, cat_cols),
            ("num", num_pipe, num_cols),
        ]
    )


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    features: list[str],
    param_grid: list[dict] | None = None,
) -> dict:
    grid = param_grid or RF_PARAM_GRID
    best_cfg = None
    best_rmse = float("inf")
    best_mae = None
    best_pipe = None
    trials = []

    for cfg in grid:
        rf = RandomForestRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            random_state=42,
            n_jobs=-1,
        )
        pipe = Pipeline(
            [
                ("prep", _build_preprocessor(features, use_onehot=False)),
                ("model", rf),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, None)
        mae = round(float(mean_absolute_error(y_test, preds)), 4)
        rmse = round(float(root_mean_squared_error(y_test, preds)), 4)
        trials.append({"params": cfg, "mae": mae, "rmse": rmse})

        if rmse < best_rmse:
            best_rmse = rmse
            best_mae = mae
            best_cfg = cfg
            best_pipe = pipe

    return {
        "mae": best_mae,
        "rmse": best_rmse,
        "pipeline": best_pipe,
        "best_params": best_cfg,
        "trials": trials,
    }


def evaluate_models(df: pd.DataFrame, features: list[str]) -> dict:
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train, y_train = train_df[features], train_df[TARGET]
    X_test, y_test = test_df[features], test_df[TARGET]

    rf_tuned = tune_random_forest(X_train, y_train, X_test, y_test, features)

    candidates = {
        "ridge": Pipeline(
            [
                ("prep", _build_preprocessor(features, use_onehot=True)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "adaboost": Pipeline(
            [
                ("prep", _build_preprocessor(features, use_onehot=False)),
                (
                    "model",
                    AdaBoostRegressor(
                        estimator=DecisionTreeRegressor(max_depth=5, random_state=42),
                        n_estimators=100,
                        learning_rate=0.05,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", _build_preprocessor(features, use_onehot=False)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=150,
                        learning_rate=0.05,
                        max_depth=5,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "hist_gb": Pipeline(
            [
                ("prep", _build_preprocessor(features, use_onehot=False)),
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
        ),
    }

    results = {
        "random_forest": {
            "mae": rf_tuned["mae"],
            "rmse": rf_tuned["rmse"],
            "pipeline": rf_tuned["pipeline"],
            "best_params": rf_tuned["best_params"],
            "trials": rf_tuned["trials"],
        }
    }

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0, None)
        results[name] = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
            "pipeline": pipe,
        }

    return {
        "models": results,
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
    }


def train(output_path: str | None = None, metrics_path: str | None = None) -> dict:
    df = load_data()
    if len(df) < 100:
        raise ValueError(f"Not enough rows to train: {len(df)}")

    bench = evaluate_models(df, ALL_FEATURES)
    models_res = bench["models"]

    rf_info = models_res["random_forest"]
    print("RandomForest hyperparameter tuning trials:")
    for t in rf_info.get("trials", []):
        print(f"  - {t['params']}: MAE={t['mae']}, RMSE={t['rmse']}")
    print(f"Best RandomForest params: {rf_info.get('best_params')}")

    print("Model benchmark on test split:")
    for name, info in models_res.items():
        print(f"  - {name}: MAE={info['mae']}, RMSE={info['rmse']}")

    best_name = min(models_res.keys(), key=lambda k: models_res[k]["rmse"])
    best_pipe = models_res[best_name]["pipeline"]
    print(f"Selected model by lowest RMSE: {best_name}")

    out_file = Path(output_path or os.getenv("MODEL_OUTPUT_PATH", "models/model.joblib"))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out_file)

    metrics = {
        "best_model": best_name,
        "best_rf_params": rf_info.get("best_params"),
        "rows_total": bench["rows_total"],
        "rows_train": bench["rows_train"],
        "rows_test": bench["rows_test"],
        "mae": models_res[best_name]["mae"],
        "rmse": models_res[best_name]["rmse"],
        "all_models": {
            k: {"mae": v["mae"], "rmse": v["rmse"]} for k, v in models_res.items()
        },
        "model_path": str(out_file),
    }

    if metrics_path:
        m_file = Path(metrics_path)
        m_file.parent.mkdir(parents=True, exist_ok=True)
        m_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    train()
