from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FEATURES = [
    "category_slug",
    "brand",
    "min_price",
    "price_ratio_to_cat",
    "rating",
    "reviews_count",
    "reviews_gain_prev_7d",
]
TARGET = "target_reviews_gain_7d"


def bootstrap_metrics_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    maes, rmses = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        maes.append(mean_absolute_error(yt, yp))
        rmses.append(root_mean_squared_error(yt, yp))
    return (
        (float(np.quantile(maes, 0.025)), float(np.quantile(maes, 0.975))),
        (float(np.quantile(rmses, 0.025)), float(np.quantile(rmses, 0.975))),
    )


def main():
    df = pd.read_csv("db/data.csv")
    if "snapshot_date" in df.columns:
        df = df.sort_values("snapshot_date").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    y_train = train_df[TARGET].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=float)

    # Простые правила для сравнения с моделью
    pred_prev = test_df["reviews_gain_prev_7d"].to_numpy(dtype=float)
    pred_mean = np.full_like(y_test, fill_value=float(np.mean(y_train)))

    print("[Baseline rules on test split]")
    for name, pred in [("prev_7d_gain", pred_prev), ("train_mean", pred_mean)]:
        print(
            f"  - {name}: MAE={mean_absolute_error(y_test, pred):.4f}, "
            f"RMSE={root_mean_squared_error(y_test, pred):.4f}"
        )

    model_path = Path("models/model.joblib")
    if not model_path.exists():
        print("models/model.joblib not found, skipping model audit.")
        return

    model = joblib.load(model_path)
    preds = model.predict(test_df[FEATURES])

    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    mae_ci, rmse_ci = bootstrap_metrics_ci(y_test, preds)

    print("\n[Final model metrics + 95% bootstrap CI]")
    print(f"  - MAE={mae:.4f}, 95% CI=[{mae_ci[0]:.4f}; {mae_ci[1]:.4f}]")
    print(f"  - RMSE={rmse:.4f}, 95% CI=[{rmse_ci[0]:.4f}; {rmse_ci[1]:.4f}]")

    # Важность признаков (если доступно у итогового эстиматора)
    estimator = getattr(model, "named_steps", {}).get("model", model)
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        prep = getattr(model, "named_steps", {}).get("preprocessor")
        names = list(prep.get_feature_names_out()) if prep and hasattr(prep, "get_feature_names_out") else None
        if names and len(names) == len(importances):
            top = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)[:10]
            print("\n[Top-10 feature importances]")
            for k, v in top:
                print(f"  - {k}: {v:.4f}")

    # Разбор ошибок
    test_df["pred"] = preds
    test_df["abs_err"] = np.abs(y_test - preds)

    print("\n[Top-5 largest errors]")
    cols = [c for c in ["product_id", "category_slug", "brand", TARGET, "pred", "abs_err"] if c in test_df.columns]
    print(test_df.sort_values("abs_err", ascending=False)[cols].head(5).round(3).to_string(index=False))

    print("\n[Mean abs error by top-5 categories in test]")
    cat_err = (
        test_df.groupby("category_slug")
        .agg(n=("abs_err", "count"), mae=("abs_err", "mean"))
        .sort_values("n", ascending=False)
        .head(5)
    )
    print(cat_err.round(3).to_string())


if __name__ == "__main__":
    main()
