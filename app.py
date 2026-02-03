import json
import uvicorn
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from prophet import Prophet
from prophet.serialize import model_from_json
import pandas as pd
from datetime import datetime

app = FastAPI(title="Prophet Forecasting API")

# Default last_historical_date dari data awal (ganti jika perlu)
LAST_HISTORICAL_DATE = pd.to_datetime('2025-12-31')  # Dari max date di CSV training Anda

# Load model saat app start
with open('prophet_model_total.json', 'r') as f:
    model_json = json.load(f)
m_total = model_from_json(model_json)

# Default regressors (sesuaikan dengan model)
DEFAULT_REGRESSORS = {
    'is_event': 0  # Default: no event
}

class ForecastRequest(BaseModel):
    days: int = 30  # Default 30 hari

@app.get("/")
def root():
    return {"message": "Prophet Forecasting API is running. Gunakan /forecast untuk prediksi, atau /upload_data untuk update data."}

@app.post("/upload_data")
async def upload_data(file: UploadFile = File(...)):
    global LAST_HISTORICAL_DATE
    try:
        # Baca CSV dari upload
        contents = await file.read()
        df = pd.read_csv(pd.compat.StringIO(contents.decode('utf-8')))
        df['date'] = pd.to_datetime(df['date'])
        LAST_HISTORICAL_DATE = df['date'].max()
        return {"message": "Data berhasil diupload", "new_last_date": str(LAST_HISTORICAL_DATE.date())}
    except Exception as e:
        return {"error": str(e)}

@app.post("/forecast")
def forecast(request: ForecastRequest):
    days = request.days
    # Buat future dataframe
    future = m_total.make_future_dataframe(periods=days)
    # Isi regressors default
    for reg in DEFAULT_REGRESSORS:
        future[reg] = DEFAULT_REGRESSORS[reg]
    # Prediksi
    forecast = m_total.predict(future)
    # Filter hanya periode future berdasarkan last_historical_date terupdate
    future_forecast = forecast[forecast['ds'] > LAST_HISTORICAL_DATE][['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
    # Konversi ke list dict untuk JSON
    result = future_forecast.to_dict(orient='records')
    return {"forecast": result, "based_on_last_date": str(LAST_HISTORICAL_DATE.date())}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)