import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
DATA_CSV_PATH = Path(os.getenv("DATA_CSV_PATH", "db/data.csv"))
CUSTOM_OPTION = "Другое (ввести вручную)"


@st.cache_data
def load_catalog_options(csv_path: str) -> tuple[list[str], list[str]]:
    path = Path(csv_path)
    if not path.exists():
        return ["Tires"], ["Нижнекамскшина"]

    df = pd.read_csv(path, usecols=["category_slug", "brand"])
    categories = sorted(df["category_slug"].dropna().astype(str).str.strip().unique().tolist())
    brands = sorted(df["brand"].dropna().astype(str).str.strip().unique().tolist())
    return categories or ["Tires"], brands or ["Нижнекамскшина"]


st.set_page_config(page_title="Kaspi — прогноз отзывов за 7 дней", page_icon="📦")
st.title("Прогноз прироста отзывов товара на Kaspi за 7 дней")
st.caption("Регрессионная модель на базе исторических снапшотов")

categories, brands = load_catalog_options(str(DATA_CSV_PATH))
category_options = categories + [CUSTOM_OPTION]
brand_options = brands + [CUSTOM_OPTION]

default_cat_idx = category_options.index("Tires") if "Tires" in category_options else 0
default_brand_idx = (
    brand_options.index("Нижнекамскшина") if "Нижнекамскшина" in brand_options else 0
)

col1, col2 = st.columns(2)
with col1:
    selected_category = st.selectbox(
        "Категория (category_slug)", options=category_options, index=default_cat_idx
    )
    if selected_category == CUSTOM_OPTION:
        category_slug = st.text_input("Введите категорию вручную", value="")
    else:
        category_slug = selected_category

    selected_brand = st.selectbox(
        "Бренд (brand)", options=brand_options, index=default_brand_idx
    )
    if selected_brand == CUSTOM_OPTION:
        brand = st.text_input("Введите бренд вручную", value="")
    else:
        brand = selected_brand

    min_price = st.number_input("Минимальная цена, ₸", min_value=1.0, value=53750.0, step=500.0)
    price_ratio_to_cat = st.number_input(
        "Отношение цены к медиане категории", min_value=0.01, value=1.2, step=0.05
    )

with col2:
    rating = st.slider("Рейтинг карточки", min_value=0.0, max_value=5.0, value=4.8, step=0.1)
    reviews_count = st.number_input("Текущее число отзывов", min_value=0, value=17, step=1)
    reviews_gain_prev_7d = st.number_input(
        "Прирост отзывов за прошлые 7 дней", min_value=0, value=2, step=1
    )

submitted = st.button("Рассчитать прогноз", type="primary")

if submitted:
    payload = {
        "category_slug": category_slug.strip() or "unknown",
        "brand": brand.strip() or "unknown",
        "min_price": float(min_price),
        "price_ratio_to_cat": float(price_ratio_to_cat),
        "rating": float(rating),
        "reviews_count": int(reviews_count),
        "reviews_gain_prev_7d": int(reviews_gain_prev_7d),
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            pred = data["predicted_reviews_gain_7d"]
            st.success(f"Ожидаемый прирост отзывов за 7 дней: **{pred:.2f}**")
        else:
            st.error(f"Ошибка API ({resp.status_code}): {resp.text}")
    except requests.RequestException as exc:
        st.error(f"Не удалось подключиться к API ({API_URL}): {exc}")
