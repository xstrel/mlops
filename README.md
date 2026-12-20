# Предсказание цены жилья

## ДЗ2

Для всех частей подходит Python 3.11. Команды запускаются из корня проекта без Docker. Зависимости можно установить отдельно для каждой части. [Pull requests](https://github.com/xstrel/mlops/pulls?q=is%3Apr+is%3Amerged) показывают изменения по веткам.

### Эксперименты MLflow

В [03_mlflow.ipynb](03_mlflow.ipynb) сохранены результаты двух запусков. Сравнение можно посмотреть прямо на GitHub.

Для повторного запуска положите исходный CSV в `data/listings.csv` или укажите ключи S3 в `.env` по инструкции ДЗ1. Из корня проекта запустите JupyterLab и выполните все ячейки ноутбука.

```bash
pip install -r requirements-mlflow.txt
jupyter lab 03_mlflow.ipynb
```

В обучающей выборке 16 120 объявлений, в тестовой 4 031. Оба леса проверены на одной выборке. При глубине 16 средняя абсолютная ошибка меньше на 19,75.

| Деревья | Глубина | MAE | RMSE | R² |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 8 | 89,601 | 214,760 | 0,646 |
| 50 | 16 | 69,853 | 182,034 | 0,746 |

Параметры и метрики остаются в локальной базе `mlflow.db`. В папке `mlruns/` у каждого запуска есть свой артефакт `model.pkl` со всеми преобразованиями и моделью. Сервер MLflow не нужен.

### Тесты

```bash
pip install -r requirements-test.txt
pytest
```

В файле [tests/test_pipeline.py](tests/test_pipeline.py) проверяются чтение CSV, очистка цены, обработка пропусков и новых категорий, число прогнозов, сохранение и загрузка модели, запрос `POST /predict`. Тесты используют четыре строки для обучения, имитацию S3 и встроенный клиент FastAPI. Docker и ключи не нужны.

### GitHub Actions

При каждом push и открытии или обновлении pull request [workflow](.github/workflows/tests.yml) устанавливает Python 3.11 и тестовые зависимости на Ubuntu, затем запускает `pytest`. [Результаты проверок](https://github.com/xstrel/mlops/actions/workflows/tests.yml) доступны на вкладке Actions.

### Анализ прогнозов в Streamlit

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

[Приложение](app.py) сразу показывает два примера по 100 прогнозов модели с глубиной 16 на тестовой выборке. [Базовая выборка](examples/baseline.csv) содержит цены жилья для одного или двух гостей, [новая](examples/new.csv) для трёх и более. Разница показывает, как состав выборки влияет на распределение прогнозов.

Загрузите в боковой панели один CSV для анализа или два для сравнения. После загрузки первого файла примеры отключаются. Используйте UTF-8 и запятые между полями. Назовите столбец прогнозов `prediction`, `y_pred`, `predicted_price` или `price`, как в ответе API.

Для каждой выборки видны число объектов, средняя цена и медиана. Гистограмма показывает доли в процентах, поэтому можно сравнивать файлы разного размера. Второй график показывает медиану, разброс и выбросы. Строки без числового прогноза пропускаются с предупреждением.

## ДЗ1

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

В файле `s3://mlops26-course-bucket/prepared/listings.csv` хранятся объявления недвижимости с признаками (`accommodates`, `bedrooms`, `room_type`, `neighbourhood_cleansed` и т. д.) и целевой переменной `price`.

Нужны ключи доступа к бакету. Получите их у преподавателя и положите в `.env` (см. ниже). В образ и `compose.yaml` ключи не попадают.

## Требования

- Docker 24+ и Docker Compose v2.17+ (`docker compose version`)
- Windows: Docker Desktop с WSL 2
- Python 3.11+ и Jupyter нужны, если хотите запускать ноутбуки локально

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

> Windows cmd: `copy .env.example .env` вместо `cp`. Исключения в `.gitignore` и `.dockerignore` защищают `.env` от добавления в Git и образ.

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

Если обучение завершится с ошибкой, `depends_on` не даст запуститься сервису `api`.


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
├── model.pkl
└── metrics.json
```
