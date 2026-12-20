"""Assignment endpoint tests for /predict-risk, /triage and /ask."""

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app import app


client = TestClient(app)
ROOT = Path(__file__).resolve().parents[1]


def cleaned_order_payload():
    orders = pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv")
    row = orders.iloc[0].drop(labels=["refund_requested"])
    return json.loads(row.to_json())


def test_predict_risk_accepts_cleaned_order_record():
    payload = cleaned_order_payload()
    response = client.post("/predict-risk", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["prediction"]["order_id"] == payload["order_id"]
    assert 0 <= body["prediction"]["refund_risk_probability"] <= 1
    assert body["prediction"]["model_version"] == "v2"


def test_predict_risk_rejects_missing_customer_id():
    payload = cleaned_order_payload()
    payload.pop("customer_id")

    response = client.post("/predict-risk", json=payload)

    assert response.status_code == 422


def test_predict_risk_rejects_refund_target_field():
    payload = cleaned_order_payload()
    payload["refund_requested"] = 0

    response = client.post("/predict-risk", json=payload)

    assert response.status_code == 422


def test_triage_accepts_ticket_text():
    response = client.post(
        "/triage",
        json={"ticket_text": "My UPI refund has not arrived after seven days."},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["classification"]["category"] == "refund_status"


def test_triage_rejects_blank_ticket_text():
    response = client.post("/triage", json={"ticket_text": "   "})

    assert response.status_code == 422


def test_ask_runs_agent_with_session_and_trace():
    response = client.post(
        "/ask",
        json={
            "message": "How long does a UPI refund take after approval?",
            "session_id": "assignment-api-test",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["session_id"] == "assignment-api-test"
    assert "2 to 3 business days" in body["answer"]
    assert "[P02]" in body["answer"]
    assert isinstance(body["trace"], list)
    assert all(
        {"thought", "action", "action_input", "observation"} <= set(entry)
        for entry in body["trace"]
    )


def test_ask_rejects_blank_message():
    response = client.post(
        "/ask",
        json={"message": "   ", "session_id": "assignment-api-test"},
    )

    assert response.status_code == 422


def test_search_policy_remains_available():
    response = client.post(
        "/search_policy",
        json={"query": "How long does a UPI refund take after approval?"},
    )
    assert response.status_code == 200
    assert response.json()["policy_reference"] == "P02"


def test_ask_requires_session_id():
    response = client.post("/ask", json={"message": "How long does a card refund take?"})
    assert response.status_code == 422
