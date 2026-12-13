from datetime import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import sys

from airflow import DAG
from airflow.operators.python import PythonOperator
import psycopg2

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/opt/project")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from training.train import train as run_training  # noqa: E402

SHARED_MODELS_DIR = Path(os.getenv("SHARED_MODELS_DIR", "/opt/airflow/models"))
STAGING_MODEL_PATH = SHARED_MODELS_DIR / "model_new.joblib"
STAGING_METRICS_PATH = SHARED_MODELS_DIR / "metrics_new.json"
ACTIVE_MODEL_PATH = Path(os.getenv("MODEL_PATH", str(SHARED_MODELS_DIR / "model.joblib")))
MAX_ALLOWED_MAE = float(os.getenv("MAX_ALLOWED_MAE", "5.0"))
MIN_ROWS_THRESHOLD = int(os.getenv("MIN_ROWS_THRESHOLD", "1000"))


def _db_conn():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "db"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "kaspi_analytics"),
        user=os.getenv("POSTGRES_USER", "kaspi_user"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def check_data(**context):
    query = """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(*) FILTER (WHERE target_reviews_gain_7d IS NOT NULL) AS valid_target_rows
        FROM public.kaspi_niche_train_sample
    """
    with _db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            total_rows, valid_target_rows = cur.fetchone()

    logging.info("Data check: total_rows=%s, valid_target_rows=%s", total_rows, valid_target_rows)
    if valid_target_rows < MIN_ROWS_THRESHOLD:
        raise ValueError(
            f"Not enough valid rows ({valid_target_rows}) < threshold ({MIN_ROWS_THRESHOLD})"
        )


def train_model(**context):
    metrics = run_training(
        output_path=str(STAGING_MODEL_PATH),
        metrics_path=str(STAGING_METRICS_PATH),
    )
    logging.info("Candidate model trained: %s", metrics)
    context["ti"].xcom_push(key="metrics", value=metrics)


def save_model(**context):
    metrics = context["ti"].xcom_pull(task_ids="train_model", key="metrics")
    if not metrics and STAGING_METRICS_PATH.exists():
        metrics = json.loads(STAGING_METRICS_PATH.read_text(encoding="utf-8"))

    if not metrics or not STAGING_MODEL_PATH.exists():
        raise FileNotFoundError("Candidate model or metrics file not found")

    mae = float(metrics["mae"])
    ACTIVE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if mae <= MAX_ALLOWED_MAE:
        shutil.copy2(STAGING_MODEL_PATH, ACTIVE_MODEL_PATH)
        logging.info(
            "Promoted new model to %s (MAE=%.4f <= threshold %.4f)",
            ACTIVE_MODEL_PATH,
            mae,
            MAX_ALLOWED_MAE,
        )
    else:
        logging.warning(
            "Skipped model replacement: MAE=%.4f exceeds threshold %.4f. Keeping existing model at %s",
            mae,
            MAX_ALLOWED_MAE,
            ACTIVE_MODEL_PATH,
        )


with DAG(
    dag_id="train_model",
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 1},
) as dag:
    check = PythonOperator(task_id="check_data", python_callable=check_data)
    train = PythonOperator(task_id="train_model", python_callable=train_model)
    save = PythonOperator(task_id="save_model", python_callable=save_model)

    check >> train >> save
