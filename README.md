# Прогноз цены жилья

Берем данные Inside Airbnb из S3 курса: `s3://mlops26-course-bucket/prepared/listings.csv`. В файле 20151 строка и 8986 объявлений, по характеристикам жилья будем предсказывать `price`

Для прогноза используем RandomForestRegressor, обработку и модель объединяем в Pipeline. Удаляем 960 точных дублей. Обучаемся на марте и июне 2026 года, сентябрь оставляем для проверки прогноза будущих цен

После удаления дублей в train 12570 строк, в test 6621. Один listing_id может встречаться на разных датах, в том числе в train и test. listing_id и snapshot_date в признаки не включаем

## Структура

- `01_training.ipynb` - читаем данные и обучаем модель
- `02_pipeline.ipynb` - собираем Pipeline, сохраняем и загружаем модель
- `03_mlflow.ipynb` - записываем эксперименты и сравниваем параметры
- `requirements-mlflow.txt` - зависимости для MLflow
- `tests/` - тесты подготовки данных, Pipeline и API
- `requirements-test.txt` - зависимости для тестов
- `.github/workflows/tests.yml` - запуск тестов в GitHub Actions
- `app.py` - анализ и сравнение прогнозов в Streamlit
- `examples/` - CSV с примерами прогнозов
- `requirements-streamlit.txt` - зависимости для Streamlit
- `train.py` - обучение без Jupyter
- `api.py` - API для получения прогноза
- `Dockerfile.train`, `Dockerfile.api` - образы обучения и API
- `compose.yaml` - запуск контейнеров
- `request.json` - пример запроса
- `requirements.txt` - зависимости
- `artifacts/` - сохраненная модель и метрики

## Настройка S3

Сначала создадим файл с настройками, команду запускаем из папки проекта:

```bash
cp .env.example .env
```

В `.env` указываем ключи курса в `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Остальные настройки уже заполнены:

- `S3_ENDPOINT_URL` - адрес хранилища
- `AWS_DEFAULT_REGION` - регион
- `S3_BUCKET`, `S3_KEY` - бакет и путь к CSV
- `MODEL_PATH` - путь для сохранения модели

Данные читаем из S3 при запуске, отдельно скачивать CSV не нужно. Файл `.env` в Git не добавляем

## Локальный запуск

Используем Python 3.12, создаем окружение и устанавливаем зависимости:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyterlab
set -a
source .env
set +a
jupyter lab
```

Ноутбуки запускаем по порядку, ячейки выполняем сверху вниз. Для обучения без Jupyter вместо `jupyter lab` запускаем:

```bash
python train.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

После обучения модель лежит в `artifacts/model.pkl`, метрики - в `artifacts/metrics.json`. API загружает эту модель и использует ее для прогнозов

## Запуск через Docker

Обучение и API можно запустить одной командой:

```bash
docker compose up --build
```

Сначала контейнер train обучает и сохраняет модель, после его завершения стартует API с этой моделью

Отправим пример запроса из другого терминала:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

API вернет прогноз цены в поле `prediction`

Остановить контейнеры можно так:

```bash
docker compose down
```

Если нужно обучить модель заново, останавливаем контейнеры и повторяем `docker compose up --build`

## MLflow

Устанавливаем дополнительные зависимости:

```bash
pip install -r requirements-mlflow.txt
```

В Jupyter открываем `03_mlflow.ipynb`. Два набора параметров сравниваем на июне, обучаясь на марте. Параметры основной модели оставляем прежними, для итоговой проверки обучаем ее на марте и июне и считаем метрики на сентябре

MLflow сохраняет параметры, метрики и обученные Pipeline локально: история в `mlflow.db`, артефакты в `mlruns/`. Отдельный сервер не нужен

## Тесты

```bash
pip install -r requirements-test.txt
pytest
```

Тесты используют маленькие данные и mock S3. Полное обучение, ключи S3 и запущенный Docker не нужны

## CI

GitHub Actions запускает те же тесты при push и pull_request на Python 3.12. Для проверки не нужны Docker, данные из S3, ключи или MLflow-сервер

## Streamlit

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

В приложении смотрим число объектов, статистику, распределение и квантили прогнозов. Можно сравнить базовую и новую выборки

Для своих данных выбираем «Свои CSV» и загружаем файл со столбцом `prediction`. Базовая выборка необязательна. Если есть столбец `price`, приложение посчитает MAE и RMSE по заполненным истинным ценам

По умолчанию открываются примеры из `examples/`: по 1000 прогнозов для июня и сентября одной моделью, обученной на марте. API и S3 для приложения не нужны

## Результат

Сравниваем модель с медианой train на 6621 сентябрьском наблюдении

| Модель | MAE | RMSE |
|---|---:|---:|
| Медиана train | 145.33 | 474.30 |
| RandomForestRegressor | 83.02 | 322.67 |

У случайного леса MAE снизилась со 145.33 до 83.02, RMSE тоже стала ниже. Крупные ошибки на дорогих объявлениях остаются, поэтому RMSE заметно выше MAE
