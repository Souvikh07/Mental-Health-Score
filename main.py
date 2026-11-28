import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent


def _load_local_env(env_path: Path) -> None:
    """Populate unset environment variables from a local .env file if present."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_local_env(BASE_DIR / ".env")

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "Mental_Health_Model.pkl")))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH

SERVE_FRONTEND = os.getenv("SERVE_FRONTEND", "true").strip().lower() in {"1", "true", "yes"}

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [origin.strip() for origin in raw_origins.split(",") if origin.strip()] or ["*"]

TOP_COUNTRIES = [
    "Other",
    "India",
    "USA",
    "Canada",
    "Australia",
    "UK",
    "Germany",
    "Mexico",
    "Turkey",
    "France",
]
TOP_COUNTRY_LOOKUP = {country.lower(): country for country in TOP_COUNTRIES}

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Mental Health Signal API",
    description="Predicts a student's mental health score (0-10) from lifestyle and digital habit metrics.",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StudentData(BaseModel):
    age: int = Field(..., ge=10, le=100)
    gender: Literal["Male", "Female"]
    country: str = Field(..., min_length=1, max_length=100)
    academic_level: Literal["Undergraduate", "Graduate", "High School"]
    most_used_platform: Literal[
        "Facebook",
        "LinkedIn",
        "Instagram",
        "Snapchat",
        "Twitter",
        "YouTube",
        "TikTok",
        "LINE",
        "KakaoTalk",
        "VKontakte",
        "WhatsApp",
        "WeChat",
    ]
    purpose_of_use: Literal["Networking", "Education", "Entertainment", "News"]
    avg_daily_usage_hours: float = Field(..., ge=0, le=24)
    daily_unlocks: int = Field(..., ge=0)
    study_hours: float = Field(..., ge=0, le=24)
    physical_activity_hours: float = Field(..., ge=0, le=24)
    sleep_hours_per_night: float = Field(..., ge=0, le=24)
    stress_level: Literal["Medium", "Low", "Very High", "High"]

    @field_validator("country")
    @classmethod
    def validate_country(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Country must not be blank.")
        return cleaned


class PredictionResponse(BaseModel):
    predicted_mental_health_score: float


def _static_file_response(filename: str, media_type: str | None = None) -> FileResponse:
    target = BASE_DIR / filename
    if not SERVE_FRONTEND or not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(target, media_type=media_type)


@app.get("/")
def root(request: Request):
    accept = request.headers.get("accept", "")
    index_file = BASE_DIR / "index.html"
    if SERVE_FRONTEND and index_file.is_file() and "text/html" in accept:
        return FileResponse(index_file, media_type="text/html")
    return JSONResponse(
        {
            "service": "Mental Health Signal API",
            "status": "ok",
            "health": "/health",
            "docs": "/docs",
        }
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/style.css", include_in_schema=False)
def serve_css():
    return _static_file_response("style.css", "text/css")


@app.get("/script.js", include_in_schema=False)
def serve_js():
    return _static_file_response("script.js", "application/javascript")


@app.get("/config.js", include_in_schema=False)
def serve_config_js():
    return _static_file_response("config.js", "application/javascript")


@app.post("/predict", response_model=PredictionResponse)
def predict(data: StudentData):
    country_group = TOP_COUNTRY_LOOKUP.get(data.country.lower(), "Other")

    input_row = pd.DataFrame(
        [
            {
                "Age": data.age,
                "Gender": data.gender,
                "Country": data.country,
                "Academic_Level": data.academic_level,
                "Most_Used_Platform": data.most_used_platform,
                "Purpose_Of_Use": data.purpose_of_use,
                "Avg_Daily_Usage_Hours": data.avg_daily_usage_hours,
                "Daily_Unlocks": data.daily_unlocks,
                "Study_Hours": data.study_hours,
                "Physical_Activity_Hours": data.physical_activity_hours,
                "Sleep_Hours_Per_Night": data.sleep_hours_per_night,
                "Stress_Level": data.stress_level,
                "Grouped_country": country_group,
            }
        ]
    )

    prediction = float(model.predict(input_row)[0])
    clamped = max(0.0, min(10.0, prediction))
    return PredictionResponse(predicted_mental_health_score=round(clamped, 2))


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port)
