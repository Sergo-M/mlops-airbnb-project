import json
import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    s3 = boto3.client('s3', endpoint_url=os.environ['S3_ENDPOINT_URL'],
                      region_name=os.environ.get('AWS_DEFAULT_REGION', 'ru-central1'))
    response = s3.get_object(Bucket=os.environ['S3_BUCKET'], Key=os.environ['S3_KEY'])
    with response['Body'] as body:
        df = pd.read_csv(body)

    numeric = ['latitude', 'longitude', 'accommodates', 'bathrooms',
               'bedrooms', 'beds', 'minimum_nights']
    categorical = ['neighbourhood_cleansed', 'property_type', 'room_type']
    if df['listing_id'].duplicated().any():
        raise ValueError('В данных повторяются listing_id')
    if df['price'].isna().any() or (df['price'] <= 0).any():
        raise ValueError('В price должны быть положительные значения без пропусков')
    X_train, X_test, y_train, y_test = train_test_split(
        df[numeric + categorical], df['price'], test_size=0.2, random_state=42)

    prepare = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median'), numeric),
        ('category', Pipeline([
            ('fill', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical)
    ])
    pipeline = Pipeline([
        ('prepare', prepare),
        ('model', RandomForestRegressor(n_estimators=200, max_depth=12,
                                        min_samples_leaf=3, random_state=42, n_jobs=2))
    ])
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
        'test_rows': len(X_test)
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
