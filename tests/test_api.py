from fastapi.testclient import TestClient

import main

client = TestClient(main.app)

SAMPLE_PAYLOAD = {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 60,
    "study_hours": 3.0,
    "physical_activity_hours": 1.0,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium",
}


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "model_loaded": True}


def test_root_json_and_html():
    api_res = client.get("/", headers={"Accept": "application/json"})
    assert api_res.status_code == 200
    assert api_res.json()["status"] == "ok"

    html_res = client.get("/", headers={"Accept": "text/html"})
    assert html_res.status_code == 200
    assert "Mental Health" in html_res.text


def test_predict_valid():
    res = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert "predicted_mental_health_score" in body
    score = body["predicted_mental_health_score"]
    assert isinstance(score, float)
    assert 0.0 <= score <= 10.0


def test_predict_country_case_and_unknown_fallback():
    res_lower = client.post("/predict", json={**SAMPLE_PAYLOAD, "country": "  india  "})
    res_exact = client.post("/predict", json={**SAMPLE_PAYLOAD, "country": "India"})
    assert res_lower.status_code == 200
    assert res_lower.json() == res_exact.json()

    res_other = client.post("/predict", json={**SAMPLE_PAYLOAD, "country": "Norway"})
    assert res_other.status_code == 200
    assert 0.0 <= res_other.json()["predicted_mental_health_score"] <= 10.0


def test_predict_validation_errors():
    res_blank_country = client.post("/predict", json={**SAMPLE_PAYLOAD, "country": "   "})
    assert res_blank_country.status_code == 422

    res_bad_age = client.post("/predict", json={**SAMPLE_PAYLOAD, "age": 5})
    assert res_bad_age.status_code == 422

    res_bad_stress = client.post("/predict", json={**SAMPLE_PAYLOAD, "stress_level": "Extreme"})
    assert res_bad_stress.status_code == 422
