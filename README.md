# Прогноз цены жилья

Берем данные Inside Airbnb из S3 курса: `s3://mlops26-course-bucket/prepared/train.csv`. В них 5724 объявления, по характеристикам жилья будем предсказывать `price`

Для прогноза используем RandomForestRegressor, обработку и модель объединяем в Pipeline. На тест оставляем 20 процентов данных

## Структура

- `01_training.ipynb` - читаем данные и обучаем модель
- `02_pipeline.ipynb` - собираем Pipeline, сохраняем и загружаем модель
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

## Результат

В тест попало 1145 объявлений, сравним модель с прогнозом медианой train:

| Модель | MAE | RMSE |
|---|---:|---:|
| Медиана train | 133.75 | 324.77 |
| RandomForestRegressor | 100.01 | 290.62 |

У случайного леса MAE снизилась со 133.75 до 100.01, RMSE тоже стала ниже. При этом крупные ошибки на дорогих объявлениях остаются, поэтому RMSE заметно выше MAE
