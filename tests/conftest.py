import numpy as np
import pandas as pd
import pytest

from train import build_pipeline, split_data


@pytest.fixture
def data():
    return pd.DataFrame({
        'listing_id': [1, 2, 3, 1, 4, 5, 1, 4, 6],
        'snapshot_date': ['2026-03-21'] * 3 + ['2026-06-19'] * 3 + ['2026-09-17'] * 3,
        'latitude': [51.5] * 9,
        'longitude': [-0.1] * 9,
        'accommodates': [2, 3, 2] * 3,
        'bathrooms': [1, np.nan, 2, 1, 2, 1, 1, 2, 1000],
        'bedrooms': [1, 2, 1] * 3,
        'beds': [1, 2, 1] * 3,
        'minimum_nights': [2] * 9,
        'neighbourhood_cleansed': ['Westminster'] * 8 + ['new district'],
        'property_type': ['Entire rental unit'] * 9,
        'room_type': ['Entire home/apt'] * 9,
        'price': [100., 120., 130., 110., 140., 150., 115., 145., 155.]
    })


@pytest.fixture
def fitted_model(data):
    X_train, _, y_train, _ = split_data(data)
    model = build_pipeline(n_estimators=5, max_depth=3, min_samples_leaf=1)
    return model.fit(X_train, y_train)
