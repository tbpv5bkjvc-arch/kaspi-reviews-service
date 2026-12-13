import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Kaspi — прогноз отзывов за 7 дней", page_icon="📦")
st.title("Прогноз прироста отзывов товара на Kaspi за 7 дней")
st.caption("Регрессионная модель на базе исторических снапшотов")

with st.form("predict_form"):
    col1, col2 = st.columns(2)
    with col1:
        category_slug = st.text_input("Категория (category_slug)", value="Tires")
        brand = st.text_input("Бренд (brand)", value="Нижнекамскшина")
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

    submitted = st.form_submit_button("Рассчитать прогноз")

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
