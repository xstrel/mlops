# Прогноз цены жилья

Модель предсказывает цену жилья по данным Inside Airbnb. Для запуска нужен Python 3.11. Все команды выполняются из корня проекта.

## ДЗ2

### MLflow

[Ноутбук с результатами](03_mlflow.ipynb) сравнивает два случайных леса по 50 деревьев на одной тестовой выборке.

| Глубина | MAE | RMSE | R² |
| ---: | ---: | ---: | ---: |
| 8 | 89,601 | 214,760 | 0,646 |
| 16 | 69,853 | 182,034 | 0,746 |

Для повторного запуска положите данные в `data/listings.csv` или укажите ключи S3 в `.env`. Запустите ноутбук и выполните все ячейки.

```bash
pip install -r requirements-mlflow.txt
jupyter lab 03_mlflow.ipynb
```

MLflow сохраняет параметры и метрики в `mlflow.db`, а обученные Pipeline в `mlruns/`.

### Тесты и CI

```bash
pip install -r requirements-test.txt
pytest
```

[Тесты](tests/test_pipeline.py) проверяют подготовку данных, прогнозы, сохранение модели и `POST /predict`. [GitHub Actions](https://github.com/xstrel/mlops/actions/workflows/tests.yml) запускает их при push и pull request. Ключи и Docker не нужны.

### Streamlit

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

[Приложение](app.py) открывается с [примерами](examples). Загрузите один CSV для анализа или два для сравнения. Столбец с прогнозами должен называться `price`, `prediction`, `y_pred` или `predicted_price`.

## ДЗ1

Создайте `.env` с переменными `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Команда запускает обучение на `s3://mlops26-course-bucket/prepared/listings.csv` и сервис FastAPI.

```bash
docker compose up --build
```

После обучения откройте [документацию API](http://localhost:8000/docs).
