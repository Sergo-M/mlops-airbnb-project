from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file):
    frame = pd.read_csv(file)
    if 'prediction' not in frame:
        raise ValueError('В CSV нужен столбец prediction')
    frame['prediction'] = pd.to_numeric(frame['prediction'], errors='coerce')
    if frame.empty or not np.isfinite(frame['prediction']).all():
        raise ValueError('prediction должен содержать конечные числа без пропусков')
    return frame


st.set_page_config(page_title='Прогноз цены жилья', layout='wide')
st.title('Анализ прогнозов цены жилья')
mode = st.radio('Данные', ['Примеры', 'Свои CSV'], horizontal=True)

try:
    if mode == 'Примеры':
        root = Path(__file__).resolve().parent / 'examples'
        baseline = read_predictions(root / 'baseline_predictions.csv')
        current = read_predictions(root / 'new_predictions.csv')
        st.caption('Одна модель обучена на марте. Базовая выборка — июнь, новая — сентябрь, по 1000 наблюдений')
    else:
        baseline_file = st.file_uploader('Базовая выборка, необязательно', type=['csv'], key='baseline_csv')
        current_file = st.file_uploader('Новая выборка', type=['csv'], key='new_csv')
        if current_file is None:
            st.info('Загрузите CSV со столбцом prediction. Если есть истинные цены, добавьте столбец price')
            st.stop()
        baseline = read_predictions(baseline_file) if baseline_file is not None else None
        current = read_predictions(current_file)
except (ValueError, UnicodeError, OSError) as error:
    st.error(str(error))
    st.stop()

datasets = {'Новая': current} if baseline is None else {'Базовая': baseline, 'Новая': current}
columns = st.columns(len(datasets))
for column, (name, frame) in zip(columns, datasets.items()):
    column.metric(f'Наблюдений: {name.lower()}', f'{len(frame):,}'.replace(',', ' '))

st.subheader('Статистика прогнозов')
statistics = pd.DataFrame({
    name: frame['prediction'].agg(['mean', 'median', 'std', 'min', 'max'])
    for name, frame in datasets.items()
}).rename(index={'mean': 'Среднее', 'median': 'Медиана', 'std': 'Стандартное отклонение',
                 'min': 'Минимум', 'max': 'Максимум'})
st.dataframe(statistics.round(2))

st.subheader('Распределение прогнозов')
values = np.concatenate([frame['prediction'].to_numpy() for frame in datasets.values()])
edges = np.histogram_bin_edges(values, bins=30)
histogram = pd.DataFrame({'Цена': (edges[1:] + edges[:-1]) / 2})
for name, frame in datasets.items():
    histogram[name] = np.histogram(frame['prediction'], bins=edges)[0] / len(frame)
st.bar_chart(histogram, x='Цена', y=list(datasets), stack=False,
             x_label='Прогноз цены', y_label='Доля наблюдений')

st.subheader('Квантили прогнозов')
levels = np.linspace(0, 1, 101)
quantiles = pd.DataFrame({name: frame['prediction'].quantile(levels).to_numpy()
                          for name, frame in datasets.items()}, index=levels * 100)
st.line_chart(quantiles, x_label='Квантиль, %', y_label='Прогноз цены')

errors = {}
for name, frame in datasets.items():
    if 'price' in frame:
        price = pd.to_numeric(frame['price'], errors='coerce')
        valid = np.isfinite(price)
        if valid.any():
            difference = frame.loc[valid, 'prediction'] - price[valid]
            errors[name] = {'MAE': difference.abs().mean(), 'RMSE': np.sqrt((difference ** 2).mean()),
                            'Строк с price': int(valid.sum())}
if errors:
    st.subheader('Ошибки при наличии price')
    st.dataframe(pd.DataFrame(errors).round(2))

with st.expander('Первые строки'):
    for name, frame in datasets.items():
        st.write(name)
        st.dataframe(frame.head(20))
