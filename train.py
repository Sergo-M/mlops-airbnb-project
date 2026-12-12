import json
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC = ['latitude', 'longitude', 'accommodates', 'bathrooms',
           'bedrooms', 'beds', 'minimum_nights']
CATEGORICAL = ['neighbourhood_cleansed', 'property_type', 'room_type']
FEATURES = NUMERIC + CATEGORICAL


def read_data():
    s3 = boto3.client('s3', endpoint_url=os.environ['S3_ENDPOINT_URL'],
                      region_name=os.environ.get('AWS_DEFAULT_REGION', 'ru-central1'))
    response = s3.get_object(Bucket=os.environ['S3_BUCKET'], Key=os.environ['S3_KEY'])
    with response['Body'] as body:
        return pd.read_csv(body)


def prepare_data(df):
    required = set(FEATURES + ['listing_id', 'snapshot_date', 'price'])
    if not required.issubset(df.columns):
        raise ValueError('В данных не хватает обязательных столбцов')
    dates = pd.to_datetime(df['snapshot_date'], errors='raise')
    if dates.isna().any() or df['listing_id'].isna().any():
        raise ValueError('listing_id и snapshot_date должны быть заполнены')
    df = df.assign(snapshot_date=dates).drop_duplicates()
    if df.duplicated(['listing_id', 'snapshot_date']).any():
        raise ValueError('В данных повторяются пары listing_id и snapshot_date')
    if not np.isfinite(df['price']).all() or (df['price'] <= 0).any():
        raise ValueError('В price должны быть положительные значения без пропусков')
    return df


def split_data(df):
    df = prepare_data(df)
    dates = df['snapshot_date']
    if dates.nunique() < 2:
        raise ValueError('Для разделения нужны хотя бы две даты')
    test = dates == dates.max()
    return df.loc[~test, FEATURES], df.loc[test, FEATURES], df.loc[~test, 'price'], df.loc[test, 'price']


def build_pipeline(n_estimators=200, max_depth=12, min_samples_leaf=3):
    prepare = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median'), NUMERIC),
        ('category', Pipeline([
            ('fill', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), CATEGORICAL)
    ])
    return Pipeline([
        ('prepare', prepare),
        ('model', RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                        min_samples_leaf=min_samples_leaf, random_state=42, n_jobs=2))
    ])


def main():
    df = read_data()
    X_train, X_test, y_train, y_test = split_data(df)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)
    baseline = DummyRegressor(strategy='median').fit(X_train, y_train)
    baseline_prediction = baseline.predict(X_test)
    metrics = {
        'MAE': mean_absolute_error(y_test, prediction),
        'RMSE': root_mean_squared_error(y_test, prediction),
        'baseline_MAE': mean_absolute_error(y_test, baseline_prediction),
        'baseline_RMSE': root_mean_squared_error(y_test, baseline_prediction),
        'train_rows': len(X_train),
        'test_rows': len(X_test),
        'train_dates': sorted(df.loc[X_train.index, 'snapshot_date'].unique().tolist()),
        'test_date': str(df.loc[X_test.index, 'snapshot_date'].max())
    }
    model_path = Path(os.environ.get('MODEL_PATH', 'artifacts/model.pkl'))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open('wb') as file:
        pickle.dump(pipeline, file)
    model_path.with_name('metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2), flush=True)
    print('Модель сохранена:', model_path, flush=True)


if __name__ == '__main__':
    main()
