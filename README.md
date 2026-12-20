# Прогноз цены жилья

Модель предсказывает цену жилья по данным Inside Airbnb. Проект использует Python 3.11. Команды выполняются из корня проекта.

## ДЗ2

### MLflow

В [ноутбуке](03_mlflow.ipynb) сравниваются два случайных леса по 50 деревьев. При глубине 16 средняя абсолютная ошибка на тестовой выборке снизилась с 89,60 до 69,85.

| Глубина | MAE | RMSE | R² |
| ---: | ---: | ---: | ---: |
| 8 | 89,601 | 214,760 | 0,646 |
| 16 | 69,853 | 182,034 | 0,746 |

Данные загружаются из `data/listings.csv`. Если файла нет, ноутбук читает данные из S3 с ключами из `.env`.

```bash
pip install -r requirements-mlflow.txt
jupyter lab 03_mlflow.ipynb
```

Ячейки выполняются по порядку. MLflow записывает параметры и метрики в `mlflow.db` и сохраняет обученные модели в `mlruns/`.

### Тесты и CI

[Тесты](tests/test_pipeline.py) проверяют подготовку данных, прогнозы, сохранение модели и `POST /predict`. Docker и ключи S3 не требуются.

```bash
pip install -r requirements-test.txt
pytest
```

[GitHub Actions](https://github.com/xstrel/mlops/actions/workflows/tests.yml) запускает тесты при каждом push и pull request.

### Streamlit

[Приложение](app.py) открывается с [примерами](examples). Для анализа загружается один CSV, для сравнения двух выборок нужны два файла. Поддерживаются столбцы `price`, `prediction`, `y_pred` и `predicted_price`.

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

## ДЗ1

Ключи `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` задаются в `.env`. Docker Compose запускает обучение на данных из `s3://mlops26-course-bucket/prepared/listings.csv`.

```bash
docker compose up --build
```

После обучения запускается FastAPI. Описание запросов доступно в [документации API](http://localhost:8000/docs).
