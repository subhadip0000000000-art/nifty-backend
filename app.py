from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI() 
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://financier-pro-ten.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = joblib.load("nifty_trading_model.pkl")

# Input schema
class MarketData(BaseModel):

    log_ret_NIFTY: float
    rsi_NIFTY: float
    ma_short_NIFTY: float
    ma_long_NIFTY: float

    log_ret_RELIANCE: float
    rsi_RELIANCE: float
    ma_short_RELIANCE: float
    ma_long_RELIANCE: float

    log_ret_HDFCBANK: float
    rsi_HDFCBANK: float
    ma_short_HDFCBANK: float
    ma_long_HDFCBANK: float

    log_ret_GOLD: float
    rsi_GOLD: float
    ma_short_GOLD: float
    ma_long_GOLD: float


@app.get("/")
def home():
    return {"message": "Nifty ML API Running"}


@app.post("/predict")
def predict(data: MarketData):

    df = pd.DataFrame([data.dict()])

    prediction = model.predict(df)[0]

    return {
        "prediction": float(prediction)
    }