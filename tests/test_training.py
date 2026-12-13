from io import BytesIO
import pickle
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import train


def test_read_s3(monkeypatch, data):
    body = BytesIO(data.to_csv(index=False).encode())
    client = MagicMock()
    client.get_object.return_value = {'Body': body}
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(train.boto3, 'client', factory)
    monkeypatch.setenv('S3_ENDPOINT_URL', 'https://storage.example.test')
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'ru-central1')
    monkeypatch.setenv('S3_BUCKET', 'test-bucket')
    monkeypatch.setenv('S3_KEY', 'prepared/listings.csv')
    actual = train.read_data()
    pd.testing.assert_frame_equal(actual, data, check_dtype=False)
    factory.assert_called_once_with('s3', endpoint_url='https://storage.example.test', region_name='ru-central1')
    client.get_object.assert_called_once_with(Bucket='test-bucket', Key='prepared/listings.csv')
    assert body.closed


def test_temporal_split_and_exact_duplicates(data):
    duplicated = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    X_train, X_test, y_train, y_test = train.split_data(duplicated)
    assert len(X_train) == len(y_train) == 6
    assert len(X_test) == len(y_test) == 3
    assert data.loc[X_train.index, 'snapshot_date'].max() < data.loc[X_test.index, 'snapshot_date'].min()
    assert set(data.loc[X_train.index, 'listing_id']) & set(data.loc[X_test.index, 'listing_id'])
    assert X_train.columns.tolist() == train.FEATURES
    assert 'price' not in X_train and 'listing_id' not in X_train and 'snapshot_date' not in X_train


def test_conflicting_listing_date(data):
    conflict = data.iloc[[0]].assign(price=999.)
    with pytest.raises(ValueError, match='пары listing_id и snapshot_date'):
        train.prepare_data(pd.concat([data, conflict], ignore_index=True))


@pytest.mark.parametrize('price', [0., -1., np.nan, np.inf])
def test_invalid_price(data, price):
    data.loc[0, 'price'] = price
    with pytest.raises(ValueError, match='положительные'):
        train.prepare_data(data)


def test_missing_column(data):
    with pytest.raises(ValueError, match='обязательных столбцов'):
        train.prepare_data(data.drop(columns='room_type'))


@pytest.mark.parametrize('date', [None, 'not a date'])
def test_invalid_date(data, date):
    data.loc[0, 'snapshot_date'] = date
    with pytest.raises(ValueError):
        train.prepare_data(data)


def test_one_snapshot(data):
    with pytest.raises(ValueError, match='хотя бы две даты'):
        train.split_data(data.iloc[:3])


def test_transformations_only_fit_on_train(data, fitted_model):
    X_train, X_test, _, _ = train.split_data(data)
    prepare = fitted_model.named_steps['prepare']
    imputer = prepare.named_transformers_['numeric']
    np.testing.assert_allclose(imputer.statistics_, X_train[train.NUMERIC].median().to_numpy())
    transformed = prepare.transform(X_test)
    assert np.isfinite(transformed).all()
    assert transformed.shape[0] == len(X_test)
    assert transformed.shape[1] == fitted_model.named_steps['model'].n_features_in_
    prediction = fitted_model.predict(X_test)
    assert prediction.shape == (len(X_test),)
    assert np.isfinite(prediction).all()


def test_pickle_roundtrip(tmp_path, data, fitted_model):
    path = tmp_path / 'model.pkl'
    with path.open('wb') as file:
        pickle.dump(fitted_model, file)
    with path.open('rb') as file:
        loaded = pickle.load(file)
    _, X_test, _, _ = train.split_data(data)
    np.testing.assert_allclose(loaded.predict(X_test), fitted_model.predict(X_test), rtol=0, atol=1e-12)
