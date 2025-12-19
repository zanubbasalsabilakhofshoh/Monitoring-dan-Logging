import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
import psutil

from typing import Annotated
from pydantic import BaseModel, Field

MODEL_PATH = "models/model.pkl"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Heart Disease Inference API")


api_requests_total = Counter("api_requests_total", "Total inference requests")
model_invocation_errors_total = Counter("model_invocation_errors_total", "Total inference errors")
prediction_latency_seconds = Histogram("prediction_latency_seconds", "Inference latency (seconds)")
cpu_usage_percent = Gauge("cpu_usage_percent", "CPU usage percent")
memory_usage_percent = Gauge("memory_usage_percent", "Memory usage percent")

class InferenceRequest(BaseModel):
    features: Annotated[list[float], Field(min_length=13, max_length=13)]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/trigger_error")
def trigger_error():
    model_invocation_errors_total.inc()
    raise HTTPException(status_code=500, detail="Intentional error for alert testing")

@app.post("/predict")
def predict(req: InferenceRequest):
    api_requests_total.inc()
    cpu_usage_percent.set(psutil.cpu_percent(interval=None))
    memory_usage_percent.set(psutil.virtual_memory().percent)

    try:
        x = np.array(req.features, dtype=float).reshape(1, -1)

        start = time.time()
        with prediction_latency_seconds.time():
            pred = model.predict(x)[0]
        elapsed = time.time() - start

        return {"prediction": int(pred), "latency_sec": elapsed}
    except Exception as e:
        model_invocation_errors_total.inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
