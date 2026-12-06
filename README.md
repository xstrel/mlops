# MLOps HW1: предсказание цены жилья

| Файл | Назначение |
| :--- | :--- |
| `01_read_data.ipynb` | Разведочный анализ: чтение из S3, структура датасета, пропуски, распределение цены |
| `01_training.ipynb` | Обучение модели в ноутбуке: `Pipeline` + `ColumnTransformer`, метрики, сохранение `model.pkl` |
| `train.py` | То же обучение обычным Python-скриптом (используется в Docker) |
| `serve.py` | FastAPI-сервис: `POST /predict`, `GET /health` |
| `Dockerfile` | Образ для обучения (`train.py`) |
| `Dockerfile.serve` | Образ для сервиса (`serve.py`) |
| `compose.yaml` | Оркестрация: `train` завершается с кодом 0, затем стартует `api` |
| `requirements.txt` | Зависимости обучения |
| `requirements-serve.txt` | Зависимости сервиса |
| `.env.example` | Шаблон переменных окружения |
| `.gitignore` / `.dockerignore` | Исключают ключи, `model.pkl`, кеши |

## Данные

Датасет: `s3://mlops26-course-bucket/prepared/listings.csv` — объявления недвижимости с признаками (`accommodates`, `bedrooms`, `room_type`, `neighbourhood_cleansed` и т. д.) и целевой переменной `price`.

Нужны ключи доступа к бакету. Получите их у преподавателя и положите в `.env` (см. ниже). В образ и `compose.yaml` ключи не попадают.

## Требования

- Docker 24+ и Docker Compose v2.17+ (`docker compose version`)
- Windows: Docker Desktop с WSL 2
- Python 3.11+ и Jupyter — только если хотите запускать ноутбуки локально

## Настройка

```bash
git clone https://github.com/xstrel/mlops.git
cd mlops

cp .env.example .env
```

Откройте `.env` и впишите ключи:

```text
AWS_ACCESS_KEY_ID=YCAJ...
AWS_SECRET_ACCESS_KEY=...
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_REGION=ru-central1
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
TARGET_COLUMN=price
```

> Windows cmd: `copy .env.example .env` вместо `cp`. Файл `.env` в `.gitignore` и `.dockerignore` — в Git и в образ не попадает.

## Быстрый старт: обучение + API одной командой

```bash
docker compose up --build
```

Что происходит:

1. Собираются два образа: `mlops-train` и `mlops-serve`.
2. Сервис `train` читает CSV из S3, обучает `Pipeline` (`ColumnTransformer` + `RandomForestRegressor`), сохраняет `model.pkl` и `metrics.json` в volume `mlops-model-data`, **завершается с кодом 0**.
3. Сервис `api` стартует **только после** успешного завершения `train` (`depends_on: condition: service_completed_successfully`), загружает `model.pkl` из того же volume **без обучения** и начинает принимать запросы на `http://localhost:8000`.

Ожидаемый фрагмент лога:

```
mlops-train  | [5/6] MAE=61.77 RMSE=171.64 R2=0.7739 MAPE=31.46%
mlops-train  | [6/6] Saved /app/artifacts/model.pkl (...) and /app/artifacts/metrics.json
mlops-train exited with code 0

mlops-api    | Loaded model from /app/artifacts/model.pkl: Pipeline
mlops-api    | Pipeline steps: ['preprocessor', 'regressor']
mlops-api    | INFO:     Uvicorn running on http://0.0.0.0:8000
```

Если `train` упадёт (например, неверный `S3_KEY`), `api` не запустится — это ожидаемое поведение `depends_on`.


## Метрики модели

Тестовая выборка (20 % от 20 151 объявления, `random_state=42`):

| Метрика | Значение |
| :--- | :--- |
| MAE | ≈ 61.8 |
| RMSE | ≈ 171.6 |
| R² | ≈ 0.774 |
| MAPE | ≈ 31.5 % |
| Средняя цена в test | 246.71 |

Метрики сохраняются в `metrics.json` рядом с моделью (в volume). Небольшие отклонения от ноутбука возможны из-за `n_jobs=-1` в `RandomForestRegressor`.

## Структура артефактов в volume

```
/app/artifacts/
├── model.pkl       # Pipeline(preprocessor + RandomForestRegressor)
└── metrics.json    # MAE, RMSE, R², MAPE + метаданные запуска
