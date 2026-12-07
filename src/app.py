from pathlib import Path
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

from embeddings import get_text_embedding
from llm_helper import generate_ad_text
from db import save_log

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "catboost_price.cbm"

st.set_page_config(page_title="Smart Listing Assistant", page_icon="🚗", layout="centered")

@st.cache_resource
def load_price_model():
    """Загружает обученную модель CatBoost один раз при старте."""
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model


st.title("🚗 Smart Listing Assistant")
st.caption("Оценка рыночной стоимости авто (PyTorch + CatBoost) и генерация объявления (LLM)")

with st.form("listing_form"):
    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Марка автомобиля", ["Toyota", "Kia", "Hyundai", "Lada", "Volkswagen", "BMW"])
        year = st.number_input("Год выпуска", min_value=2000, max_value=2025, value=2018)
    with col2:
        transmission = st.selectbox("Коробка передач", ["АКПП", "МКПП", "Вариатор", "Робот"])
        mileage = st.number_input("Пробег (км)", min_value=0, max_value=500_000, value=85_000, step=5_000)

    raw_notes = st.text_area(
        "Заметки о состоянии автомобиля (черновик)",
        value="Один владелец, родной пробег, без ДТП, обслуживалась вовремя, два комплекта резины.",
        height=100,
    )
    submitted = st.form_submit_button("Рассчитать цену и создать объявление", use_container_width=True)

if submitted:
    if not MODEL_PATH.exists():
        st.error("Модель не найдена! Сначала запустите src/train.py.")
    else:
        with st.spinner("Анализируем текст на PyTorch и оцениваем цену в CatBoost..."):
            model = load_price_model()

            # Получаем эмбеддинг черновика через PyTorch
            emb = get_text_embedding(raw_notes)
            emb_dict = {f"emb_{i}": float(emb[i]) for i in range(len(emb))}

            # Собираем строку признаков точно в том же формате, что при обучении
            row_data = {
                "brand": brand,
                "year": year,
                "mileage": mileage,
                "transmission": transmission,
                **emb_dict,
            }
            input_df = pd.DataFrame([row_data])
            predicted_price = float(model.predict(input_df)[0])

        st.success("Оценка завершена!")
        st.metric(label="Рекомендованная рыночная цена", value=f"{predicted_price:,.0f} ₽")

        with st.spinner("Генерируем продающее объявление через LLM..."):
            ad_text = generate_ad_text(
                brand=brand,
                year=year,
                mileage=mileage,
                transmission=transmission,
                raw_notes=raw_notes,
                predicted_price=predicted_price,
            )

        st.subheader("📝 Готовое объявление для Авито")
        st.markdown(ad_text)

        # Сохраняем результат в базу данных SQLite
        save_log(brand, year, mileage, transmission, raw_notes, predicted_price, ad_text)
        st.toast("Результат сохранён в базу данных SQLite!")
