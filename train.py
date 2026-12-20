import json
import os
import pickle
import sys
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError, NoCredentialsError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def env(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.environ.get(name, default)
    if required and not value:
        raise SystemExit(f"[config] Environment variable {name!r} is required")
    return value


def make_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=env("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=env("S3_REGION", "ru-central1"),
    )


def read_s3_csv(s3, bucket: str, key: str, **read_kwargs) -> pd.DataFrame:
    response = s3.get_object(Bucket=bucket, Key=key)
    body = response["Body"]
    try:
        return pd.read_csv(body, **read_kwargs)
    finally:
        body.close()


def prepare_data(df, target="price"):
    if target not in df.columns:
        raise SystemExit(
            f"[data] Target column {target!r} not found. Columns: {df.columns.tolist()}"
        )

    df = df.copy()
    if df[target].dtype == object:
        cleaned = (
            df[target].astype(str)
            .str.replace(r"[^\d.,\-]", "", regex=True)
            .str.replace(",", ".", regex=False)
        )
        df[target] = pd.to_numeric(cleaned, errors="coerce")
    df = df.dropna(subset=[target]).reset_index(drop=True)
    return df.drop(columns=[target]), df[target].astype(float)


def save_pipeline(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def build_pipeline(numeric_features, categorical_features, random_state: int) -> Pipeline:
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def main() -> int:
    bucket = env("S3_BUCKET", "mlops26-course-bucket")
    key = env("S3_KEY", "prepared/listings.csv")
    target = env("TARGET_COLUMN", "price")
    test_size = float(env("TEST_SIZE", "0.2"))
    random_state = int(env("RANDOM_STATE", "42"))
    artifacts_dir = env("ARTIFACTS_DIR", "/app/artifacts")
    model_filename = env("MODEL_FILENAME", "model.pkl")

    os.makedirs(artifacts_dir, exist_ok=True)
    s3 = make_s3_client()

    print(f"[1/6] Reading s3://{bucket}/{key}", flush=True)
    try:
        df = read_s3_csv(s3, bucket, key)
    except NoCredentialsError:
        raise SystemExit("[s3] No credentials: set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY")
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "Unknown")
        raise SystemExit(f"[s3] {code}: cannot read s3://{bucket}/{key}")
    print(f"      shape={df.shape}  columns={df.columns.tolist()}", flush=True)

    X, y = prepare_data(df, target)
    if len(X) != len(df):
        print(f"[2/6] Dropped {len(df) - len(X)} rows without target", flush=True)

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
    print(f"[2/6] numeric={len(numeric_features)} categorical={len(categorical_features)}", flush=True)
    print(f"      numeric: {numeric_features}", flush=True)
    print(f"      categorical: {categorical_features}", flush=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )
    print(f"[3/6] train={X_train.shape} test={X_test.shape}", flush=True)
    print(f"      price train mean={y_train.mean():.2f} | test mean={y_test.mean():.2f}", flush=True)

    model = build_pipeline(numeric_features, categorical_features, random_state)
    model.fit(X_train, y_train)
    print("[4/6] Model fitted", flush=True)

    y_pred = model.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))
    mask = y_test.values != 0
    mape = (
        float(np.mean(np.abs((y_test.values[mask] - y_pred[mask]) / y_test.values[mask])) * 100)
        if mask.any() else float("nan")
    )
    print(
        f"[5/6] MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f} MAPE={mape:.2f}%",
        flush=True,
    )

    model_path = os.path.join(artifacts_dir, model_filename)
    save_pipeline(model, model_path)

    metrics_payload = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "task": "regression",
        "s3_bucket": bucket,
        "s3_key": key,
        "target_column": target,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features_raw": int(X.shape[1]),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "model_class": type(model.named_steps["regressor"]).__name__,
        "serialization": "pickle",
        "test_size": test_size,
        "random_state": random_state,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape_percent": mape,
            "y_test_mean": float(y_test.mean()),
            "y_test_std": float(y_test.std()),
        },
    }
    metrics_path = os.path.join(artifacts_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    size_kb = os.path.getsize(model_path) / 1024
    print(f"[6/6] Saved {model_path} ({size_kb:.1f} KB) and {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())