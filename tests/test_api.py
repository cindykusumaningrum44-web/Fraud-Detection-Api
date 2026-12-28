from app import app


def test_health():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["model_loaded"] is True


def test_predict():
    client = app.test_client()
    response = client.post("/predict", json={"location": 1, "amount": 250.0})
    assert response.status_code == 200
    body = response.json
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["decision"] in {"ALLOW", "REVIEW", "BLOCK"}


def test_predict_rejects_missing_amount():
    client = app.test_client()
    response = client.post("/predict", json={"location": 1})
    assert response.status_code == 422


def test_predict_returns_a_prediction_id():
    client = app.test_client()
    response = client.post("/predict", json={"location": 1, "amount": 250.0})
    assert response.status_code == 200
    assert len(response.json["prediction_id"]) == 32


def test_feedback_rejects_incomplete_payload():
    client = app.test_client()
    assert client.post("/feedback", json={}).status_code == 422
    assert client.post("/feedback", json={"prediction_id": "abc"}).status_code == 422


def test_feedback_is_stored(tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "FEEDBACK_DB", str(tmp_path / "feedback.db"))
    client = app.test_client()

    response = client.post(
        "/feedback",
        json={"prediction_id": "abc123", "actual_is_fraud": 1, "source": "test"},
    )
    assert response.status_code == 201

    with app_module.feedback_conn() as conn:
        row = conn.execute(
            "SELECT actual_is_fraud, source FROM feedback WHERE prediction_id = ?",
            ("abc123",),
        ).fetchone()
    assert row == (1, "test")
