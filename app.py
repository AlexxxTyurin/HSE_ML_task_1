import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / "best_model.pickle").open("rb") as file:
        return pickle.load(file)


def prepare_car(car, saved):
    row = pd.DataFrame([car])
    # В train mileage измеряется в км/кг. Бензин и дизель вводим в км/л.
    density = saved["density_kg_per_litre"].get(car["fuel"], 1)
    if car["mileage"] is not None:
        row["mileage"] = car["mileage"] / density
    medians = saved["train_medians"]
    row[medians.index] = row[medians.index].astype(float).fillna(medians)

    age = saved["reference_year"] - row["year"]
    automatic = row["transmission"].eq("Automatic")
    return row.assign(
        power_auto=row["max_power"] * automatic,
        age_auto=age * automatic,
        km_diesel=row["km_driven"] * row["fuel"].eq("Diesel"),
        age_squared=age ** 2,
        power_squared=row["max_power"] ** 2,
    )


st.set_page_config(page_title="Цена автомобиля")
st.title("Цена подержанного автомобиля")
prediction, eda, weights_tab = st.tabs(["Прогноз цены", "Графики EDA", "Веса модели"])

saved = load_model()
model = saved["model"]
transformer = model.regressor_.named_steps["columntransformer"]
ridge = model.regressor_.named_steps["ridge"]
encoder = transformer.named_transformers_["cat"]
categories = dict(zip(encoder.feature_names_in_, encoder.categories_))

with prediction:
    car = {}
    left, right = st.columns(2)
    with left:
        brands = categories["brand"].tolist()
        car["brand"] = st.selectbox("Марка", brands, index=brands.index("Maruti"))
        car["year"] = st.number_input("Год выпуска", 1886, int(pd.Timestamp.today().year), 2014)
        car["km_driven"] = st.number_input("Пробег, км", min_value=0, value=70000, step=1000)
        fuel_names = {"Petrol": "Бензин", "Diesel": "Дизель", "CNG": "Метан (CNG)", "LPG": "Пропан-бутан (LPG)"}
        car["fuel"] = st.selectbox("Топливо", list(fuel_names), format_func=fuel_names.get)
        gearboxes = {"Manual": "Механика", "Automatic": "Автомат"}
        car["transmission"] = st.selectbox("Коробка передач", list(gearboxes), format_func=gearboxes.get)
        sellers = {"Individual": "Частное лицо", "Dealer": "Дилер", "Trustmark Dealer": "Дилер Trustmark"}
        car["seller_type"] = st.selectbox("Продавец", list(sellers), format_func=sellers.get)
        owners = {"First Owner": "Первый", "Second Owner": "Второй", "Third Owner": "Третий",
                  "Fourth & Above Owner": "Четвёртый или больше", "Test Drive Car": "Машина для тест-драйва"}
        car["owner"] = st.selectbox("Владелец по счёту", list(owners), format_func=owners.get)
    with right:
        seats = categories["seats"].tolist()
        car["seats"] = st.selectbox("Число мест", seats, index=seats.index(5))
        st.caption("Если не знаете значение ниже, оставьте поле пустым. Модель возьмёт медиану из train.")
        unit = "км/л" if car["fuel"] in saved["density_kg_per_litre"] else "км/кг"
        car["mileage"] = st.number_input(f"Пробег на единицу топлива, {unit}", min_value=0.0, value=None, step=0.1)
        car["engine"] = st.number_input("Объём двигателя, см³", min_value=1, value=None)
        car["max_power"] = st.number_input("Максимальная мощность, bhp", min_value=0.0, value=None)
        car["torque"] = st.number_input("Крутящий момент, Н·м", min_value=0.0, value=None)
        car["max_torque_rpm"] = st.number_input("Обороты при максимальном моменте, об/мин", min_value=0, value=None)

    features = prepare_car(car, saved)
    price = model.predict(features)[0]
    if np.isfinite(price) and price > 0:
        st.metric("Прогноз цены", f"{price:,.0f} ₹".replace(",", " "))
    else:
        st.warning("Для этих значений модель не смогла оценить цену. Проверьте числа и единицы измерения.")

with eda:
    st.subheader("Как цена зависит от коробки передач и топлива")
    st.image(str(ROOT / "assets/prices_by_category.png"))
    st.caption("В train медианная цена у машин с автоматом выше. Среди видов топлива медиана у дизеля выше, чем у бензина. Выбросы на графике скрыты.")
    st.subheader("Корреляции числовых признаков в train")
    st.image(str(ROOT / "assets/correlations.png"))
    st.caption("У более мощных машин цена в целом выше. Мощность также связана с объёмом двигателя и крутящим моментом.")

with weights_tab:
    st.subheader("Коэффициенты Ridge")
    names = transformer.get_feature_names_out()
    weights = pd.Series(ridge.coef_, index=[name.split("__", 1)[-1] for name in names], name="Вес")
    weights = weights.sort_values(key=abs, ascending=False).rename_axis("Признак")
    st.caption("На графике 10 самых больших весов по модулю. Знак показывает, в какую сторону признак меняет прогноз логарифма цены при прочих равных. Числовые признаки стандартизированы.")
    st.bar_chart(weights.head(10), horizontal=True, sort=False)
    with st.expander("Все веса модели"):
        st.dataframe(weights.to_frame())
