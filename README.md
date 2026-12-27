# Kaspi Reviews Forecast Service

Репозиторий: https://github.com/tbpv5bkjvc-arch/kaspi-reviews-service
Образ Docker Hub: whykhan/kaspi-reviews-service:v1.2

## Описание и данные
- Таблица: public.kaspi_niche_train_sample (15 000 строк, сплит 80/20 по snapshot_date).
- Признаки: category_slug, brand, min_price, price_ratio_to_cat, rating, reviews_count, reviews_gain_prev_7d.
- Таргет: target_reviews_gain_7d. Метрики: MAE и RMSE.
- Лучшая модель: RandomForestRegressor (n_estimators=200, max_depth=14), MAE=0.7046, RMSE=4.6746.

## Архитектура
db (postgres:17, volume pg_data) -> airflow (DAG train_model: check_data >> train_model >> save_model, volume models_data) -> api (FastAPI :8000, /health, /predict, /docs) <-> web (Streamlit :8501).

## Запуск
1. cp .env.example .env и задать пароли/ключи Airflow.
2. docker compose --env-file .env up -d
3. Проверить http://<PUBLIC_IP>:8000/docs, /health и /predict.

## Актуальные метрики и воспроизводимость
- Модель: `RandomForestRegressor` (`n_estimators=200`, `max_depth=14`), метрики на тесте: `MAE=0.7046`, `RMSE=4.6746`.
- При разработке использовался ИИ-ассистент для генерации черновиков кода, проверок и оформления документации; все расчёты и тесты проверены локально (`pytest -q`).

## Локальный запуск (без Docker)
1. `pip install -r requirements.txt`
2. `pytest -q`
3. `uvicorn app.main:app --reload --port 8000`
4. `streamlit run web.py`
