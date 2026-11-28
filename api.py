import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


@asynccontextmanager
async def lifespan(app):
    model_path = Path(os.environ.get('MODEL_PATH', 'artifacts/model.pkl'))
    with model_path.open('rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title='Airbnb price', lifespan=lifespan)


class Listing(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1, max_length=200)
    property_type: str = Field(min_length=1, max_length=200)
    room_type: str = Field(min_length=1, max_length=200)


class Prediction(BaseModel):
    prediction: float


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict', response_model=Prediction)
def predict(listing: Listing):
    data = pd.DataFrame([listing.model_dump()])
    prediction = app.state.model.predict(data)[0]
    return {'prediction': float(prediction)}
