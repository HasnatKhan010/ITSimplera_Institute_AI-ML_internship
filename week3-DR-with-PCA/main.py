"""
FastAPI deployment for the Steel Industry Energy Consumption model.

Routes
------
GET  /            welcome page + nav
GET  /dashboard   EDA charts + model-comparison + PCA insights (matplotlib PNGs)
GET  /predict     empty prediction form
POST /predict     scores a submitted form against the saved pipeline

Run with:  uvicorn main:app --reload
"""
import os
import joblib
import pandas as pd
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pipeline import load_engineered, encode_form_input, DAY_NAMES, LOAD_TYPES
from charts import build_all_charts, build_model_chart, build_pca_chart

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="Steel Industry Energy Consumption Dashboard")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# ------------------------------------------------------------- load once --
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.joblib")
RESULTS_PATH = os.path.join(BASE_DIR, "models", "week3_results.joblib")
DATA_PATH = os.path.join(BASE_DIR, "data", "steel_industry_engineered.csv")

pipeline = joblib.load(MODEL_PATH)
meta = joblib.load(META_PATH)
week3_results = joblib.load(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else None

_df_cache = load_engineered(DATA_PATH)
_dashboard_charts = build_all_charts(_df_cache)
_model_chart = None
_pca_chart = None

if week3_results:
    _model_chart = build_model_chart(
        week3_results["cv_rmse"],
        week3_results["cv_std"],
        meta["best_model_name"],
    )
    _pca_chart = build_pca_chart(
        week3_results["evr"],
        week3_results["cum_evr"],
        week3_results["n95"],
    )

FORM_DEFAULTS = {
    "hour": 12,
    "day_of_week": "Wednesday",
    "month": 6,
    "load_type": "Medium_Load",
    "lagging_reactive_power": round(float(_df_cache["Lagging_Current_Reactive.Power_kVarh"].median()), 2),
    "leading_reactive_power": round(float(_df_cache["Leading_Current_Reactive_Power_kVarh"].median()), 2),
    "co2": round(float(_df_cache["CO2(tCO2)"].median()), 3),
    "lagging_power_factor": round(float(_df_cache["Lagging_Current_Power_Factor"].median()), 2),
    "leading_power_factor": round(float(_df_cache["Leading_Current_Power_Factor"].median()), 2),
}

STAT_CARDS = {
    "rows": f"{_df_cache.shape[0]:,}",
    "rmse": f"{meta['rmse']:.2f}",
    "mae": f"{meta['mae']:.2f}",
    "r2": f"{meta['r2']:.4f}",
    "model_name": meta["best_model_name"],
    "n_features": len(meta["feature_columns"]),
    "n95": week3_results["n95"] if week3_results else "-",
}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"stats": STAT_CARDS})


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {
        "stats": STAT_CARDS,
        "charts_img": _dashboard_charts,
        "model_chart_img": _model_chart,
        "pca_chart_img": _pca_chart,
    })


@app.get("/predict", response_class=HTMLResponse)
async def predict_form(request: Request):
    return templates.TemplateResponse(request, "predict.html", {
        "defaults": FORM_DEFAULTS, "day_names": DAY_NAMES,
        "load_types": LOAD_TYPES, "result": None, "stats": STAT_CARDS,
    })


@app.post("/predict", response_class=HTMLResponse)
async def predict_submit(
    request: Request,
    hour: int = Form(...),
    day_of_week: str = Form(...),
    month: int = Form(...),
    load_type: str = Form(...),
    lagging_reactive_power: float = Form(...),
    leading_reactive_power: float = Form(...),
    co2: float = Form(...),
    lagging_power_factor: float = Form(...),
    leading_power_factor: float = Form(...),
):
    raw = dict(
        hour=hour, day_of_week=day_of_week, month=month, load_type=load_type,
        lagging_reactive_power=lagging_reactive_power,
        leading_reactive_power=leading_reactive_power, co2=co2,
        lagging_power_factor=lagging_power_factor, leading_power_factor=leading_power_factor,
    )
    X = encode_form_input(raw)
    prediction = float(pipeline.predict(X)[0])

    # Gauge dial goes from 0 to a sensible max (a touch above the 99th
    # percentile of observed usage) so the needle sweep reads meaningfully.
    gauge_max = float(_df_cache["Usage_kWh"].quantile(0.99) * 1.15)
    gauge_pct = max(0.0, min(1.0, prediction / gauge_max))

    result = {
        "prediction": round(prediction, 2),
        "gauge_pct": round(gauge_pct, 4),
        "gauge_max": round(gauge_max, 1),
        "load_type": load_type.replace("_", " "),
    }
    return templates.TemplateResponse(request, "predict.html", {
        "defaults": raw, "day_names": DAY_NAMES,
        "load_types": LOAD_TYPES, "result": result, "stats": STAT_CARDS,
    })


@app.post("/api/predict")
async def api_predict(
    hour: int = Form(...), day_of_week: str = Form(...), month: int = Form(...),
    load_type: str = Form(...), lagging_reactive_power: float = Form(...),
    leading_reactive_power: float = Form(...), co2: float = Form(...),
    lagging_power_factor: float = Form(...), leading_power_factor: float = Form(...),
):
    """JSON endpoint used by the predict page's fetch() call for an
    instant, no-reload result -- same model, same feature encoding."""
    raw = dict(hour=hour, day_of_week=day_of_week, month=month, load_type=load_type,
               lagging_reactive_power=lagging_reactive_power,
               leading_reactive_power=leading_reactive_power, co2=co2,
               lagging_power_factor=lagging_power_factor, leading_power_factor=leading_power_factor)
    X = encode_form_input(raw)
    prediction = float(pipeline.predict(X)[0])
    gauge_max = float(_df_cache["Usage_kWh"].quantile(0.99) * 1.15)
    gauge_pct = max(0.0, min(1.0, prediction / gauge_max))
    return {"prediction": round(prediction, 2), "gauge_pct": round(gauge_pct, 4),
            "gauge_max": round(gauge_max, 1)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
