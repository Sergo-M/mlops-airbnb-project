import json
from pathlib import Path
import pickle

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from api import app


@pytest.fixture
def listing():
    return json.loads((Path(__file__).resolve().parents[1] / 'request.json').read_text())


@pytest.fixture
def client(tmp_path, monkeypatch, fitted_model):
    model_path = tmp_path / 'model.pkl'
    with model_path.open('wb') as file:
        pickle.dump(fitted_model, file)
    monkeypatch.setenv('MODEL_PATH', str(model_path))

    def forbid_fit(*args, **kwargs):
        raise AssertionError('API must not fit a model')

    monkeypatch.setattr(Pipeline, 'fit', forbid_fit)
    with TestClient(app) as test_client:
        yield test_client


def test_predict(client, fitted_model, listing):
    response = client.post('/predict', json=listing)
    assert response.status_code == 200
    assert set(response.json()) == {'prediction'}
    expected = fitted_model.predict(pd.DataFrame([listing]))[0]
    assert response.json()['prediction'] == pytest.approx(expected)
    assert client.get('/health').json() == {'status': 'ok'}


@pytest.mark.parametrize('mode', ['missing', 'null', 'unknown'])
def test_missing_and_unknown_features(client, listing, mode):
    optional = ['bathrooms', 'bedrooms', 'beds', 'minimum_nights']
    if mode == 'missing':
        for key in optional:
            listing.pop(key)
    elif mode == 'null':
        listing.update(dict.fromkeys(optional))
    else:
        listing['neighbourhood_cleansed'] = 'unseen district'
    response = client.post('/predict', json=listing)
    assert response.status_code == 200
    assert np.isfinite(response.json()['prediction'])


@pytest.mark.parametrize('changes', [{'accommodates': 0}, {'latitude': 91}, {'extra': 1}])
def test_invalid_listing(client, listing, changes):
    response = client.post('/predict', json={**listing, **changes})
    assert response.status_code == 422


def test_missing_required_features(client):
    assert client.post('/predict', json={}).status_code == 422
