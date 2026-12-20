"""Repeatable integration tests for the Swiggy Care Copilot API."""

import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from app import API_LOG_PATH, app


class TestSwiggyCareAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_root_and_health(self):
        root_response = self.client.get("/")
        health_response = self.client.get("/health")

        self.assertEqual(root_response.status_code, 200)
        self.assertEqual(health_response.status_code, 200)
        self.assertEqual(
            root_response.json()["service"],
            "Swiggy Care Copilot API",
        )

        health_data = health_response.json()
        self.assertIn("artefacts", health_data)
        self.assertIn("refund_risk_model", health_data["artefacts"])

    def test_02_refund_risk_prediction(self):
        response = self.client.post(
            "/predict_refund",
            json={"order_id": "ORD000266"},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertEqual(result["status"], "success")
        self.assertEqual(
            result["prediction"]["order_id"],
            "ORD000266",
        )
        self.assertIn(
            result["prediction"]["risk_level"],
            ("HIGH", "NORMAL"),
        )

    def test_03_unknown_order_returns_404(self):
        response = self.client.post(
            "/predict_refund",
            json={"order_id": "ORD999999"},
        )

        self.assertEqual(response.status_code, 404)

    def test_04_ticket_classification(self):
        response = self.client.post(
            "/classify_ticket",
            json={
                "ticket_text": (
                    "My refund has not been processed "
                    "even after seven days."
                )
            },
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertEqual(result["status"], "success")
        self.assertIn("category", result["classification"])
        self.assertIn("confidence", result["classification"])

    def test_05_policy_search(self):
        response = self.client.post(
            "/search_policy",
            json={
                "query": "How long does a UPI refund take after approval?"
            },
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["policy_reference"], "P02")
        self.assertIn(
            "2 to 3 business days",
            result["policy_answer"],
        )

    def test_06_out_of_scope_policy_question(self):
        response = self.client.post(
            "/search_policy",
            json={"query": "What is the capital city of Australia?"},
        )

        self.assertEqual(response.status_code, 200)

        result = response.json()
        self.assertFalse(result["sufficient"])
        self.assertIsNone(result["policy_reference"])
        self.assertEqual(
            result["policy_answer"],
            "No policy found for this question.",
        )

    def test_07_request_validation(self):
        missing_field = self.client.post(
            "/predict_refund",
            json={},
        )

        blank_field = self.client.post(
            "/search_policy",
            json={"query": "   "},
        )

        self.assertEqual(missing_field.status_code, 422)
        self.assertEqual(blank_field.status_code, 422)

    def test_08_chat_remembers_order_across_requests(self):
        session_id = "api-test-" + uuid4().hex[:12]

        first = self.client.post(
            "/chat",
            json={
                "session_id": session_id,
                "message": "My last order ID is ORD000266.",
            },
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(
            first.json()["customer_facts"]["last_order_id"],
            "ORD000266",
        )

        second = self.client.post(
            "/chat",
            json={
                "session_id": session_id,
                "message": (
                    "Please check the delay and compensation "
                    "for my last order."
                ),
            },
        )

        self.assertEqual(second.status_code, 200)

        result = second.json()
        self.assertIn("₹100", result["response"])
        self.assertIn("check_delay_compensation", result["tool_results"])
        self.assertGreaterEqual(len(result["trace"]), 5)

        delete_response = self.client.delete(
            f"/sessions/{session_id}"
        )
        self.assertEqual(delete_response.status_code, 200)

    def test_09_api_request_logging(self):
        self.client.get("/health")

        self.assertTrue(API_LOG_PATH.exists())

        log_text = API_LOG_PATH.read_text(encoding="utf-8")

        self.assertIn("# API Request Log", log_text)
        self.assertIn("GET", log_text)
        self.assertIn("/health", log_text)
        self.assertIn("Duration (ms)", log_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
