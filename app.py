from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def read_prices(file, name):
    try:
        df = pd.read_csv(file, dtype=str)
    except ValueError:
        st.error(f"{name} выборка. Не удалось прочитать CSV в кодировке UTF-8.")
        st.stop()

    df.columns = df.columns.str.strip().str.lower()
    columns = ["prediction", "y_pred", "predicted_price", "price"]
    found = [col for col in columns if col in df]
    if not found:
        st.error(f"{name} выборка. Нет столбца с прогнозами.")
        st.stop()

    prices = pd.to_numeric(df[found[0]].str.replace(",", "."), errors="coerce")
    prices = prices[np.isfinite(prices)]
    if prices.empty:
        st.error(f"{name} выборка. Нет числовых прогнозов.")
        st.stop()
    if len(prices) < len(df):
        st.warning(f"{name} выборка. Пропущено строк без прогноза: {len(df) - len(prices)}.")
    return prices


st.set_page_config(page_title="Прогнозы цен на жильё", layout="wide")
st.title("Прогнозы цен на жильё")

with st.sidebar:
    st.header("Данные")
    st.write("Для анализа загружается один CSV, для сравнения выборок нужны два файла.")
    base = st.file_uploader("Базовая выборка", type="csv")
    new = st.file_uploader("Новая выборка", type="csv")
    st.caption("Поддерживается CSV в кодировке UTF-8 с разделителем-запятой. Прогнозы читаются из столбца prediction, y_pred, predicted_price или price.")

if base is None and new is None:
    examples = Path(__file__).parent / "examples"
    base = examples / "baseline.csv"
    new = examples / "new.csv"
    st.caption("В примере сравниваются прогнозы для жилья вместимостью до двух гостей и от трёх гостей.")

samples = {}
if base is not None:
    samples["Базовая"] = read_prices(base, "Базовая")
if new is not None:
    samples["Новая"] = read_prices(new, "Новая")

for panel, name in zip(st.columns(len(samples)), samples):
    prices = samples[name]
    with panel.container(border=True):
        st.write(f"**{name} выборка**")
        count, median, mean = st.columns(3)
        count.metric("Объекты", len(prices))
        median.metric("Медиана", f"{prices.median():.2f}")
        mean.metric("Средняя цена", f"{prices.mean():.2f}")

if len(samples) == 2:
    change = samples["Новая"].median() - samples["Базовая"].median()
    st.write(f"Изменение медианы относительно базовой выборки **{change:+.2f}**")

data = pd.concat(samples, names=["Выборка", "Строка"]).reset_index(name="Цена")
colors = {"Базовая": "royalblue", "Новая": "lightseagreen"}
left, right = st.columns(2)

with left:
    st.subheader("Распределение цен")
    chart = px.histogram(
        data, x="Цена", color="Выборка", color_discrete_map=colors,
        histnorm="percent", barmode="group", nbins=25, height=320,
    )
    chart.update_layout(yaxis_title="Доля объявлений, %", legend=dict(orientation="h", y=1.2, title=""))
    st.plotly_chart(chart)

with right:
    st.subheader("Разброс цен")
    chart = px.box(
        data, x="Цена", y="Выборка", color="Выборка", color_discrete_map=colors, height=320,
    )
    chart.update_layout(showlegend=False, yaxis_title=None)
    st.plotly_chart(chart)
    st.caption("Линия показывает медиану. Прямоугольник охватывает средние 50% прогнозов.")
