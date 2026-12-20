"""Four tools available to the Swiggy Care Copilot agent."""

from pathlib import Path

import pandas as pd

from src.predict import predict_order_risk
from src.rag import answer as search_policy_answer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = PROJECT_ROOT / "data" / "processed" / "orders_clean.csv"


def _load_order(order_id):
    """Find exactly one order by its order ID."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("A valid order ID is required.")

    if not ORDERS_PATH.exists():
        raise FileNotFoundError(
            f"Order dataset not found: {ORDERS_PATH}"
        )

    orders = pd.read_csv(ORDERS_PATH)
    matches = orders[
        orders["order_id"].astype(str) == order_id.strip()
    ]

    if matches.empty:
        raise KeyError(f"Order {order_id} was not found.")

    if len(matches) > 1:
        raise ValueError(f"Duplicate records found for {order_id}.")

    return matches.iloc[0].to_dict()


def get_order_details(order_id):
    """Retrieve basic order and delivery details."""
    try:
        order = _load_order(order_id)

        details = {
            "order_id": str(order["order_id"]),
            "city": str(order["city"]),
            "membership_level": str(order["membership_level"]),
            "payment_mode": str(order["payment_mode"]),
            "order_value_inr": float(order["order_value_inr"]),
            "promised_eta_min": int(order["promised_eta_min"]),
            "actual_delivery_min": int(order["actual_delivery_min"]),
            "delivery_delay_min": max(
                0,
                int(order["actual_delivery_min"])
                - int(order["promised_eta_min"]),
            ),
            "delay_min": max(
                0,
                int(order["actual_delivery_min"])
                - int(order["promised_eta_min"]),
            ),
        }

        return {
            "status": "success",
            "tool": "get_order_details",
            "data": details,
        }

    except Exception as exc:
        return {
            "status": "error",
            "tool": "get_order_details",
            "error": str(exc),
        }


def check_delay_compensation(order_id):
    """Check wallet-credit eligibility using policy P01."""
    try:
        order = _load_order(order_id)

        promised = int(order["promised_eta_min"])
        actual = int(order["actual_delivery_min"])
        delay = max(0, actual - promised)

        if delay >= 60:
            credit = 100
            eligible = True
            reason = "Delivery was at least 60 minutes late."
        elif delay >= 30:
            credit = 50
            eligible = True
            reason = "Delivery was at least 30 minutes late."
        else:
            credit = 0
            eligible = False
            reason = "Delivery was less than 30 minutes late."

        return {
            "status": "success",
            "tool": "check_delay_compensation",
            "data": {
                "order_id": str(order["order_id"]),
                "promised_eta_min": promised,
                "actual_delivery_min": actual,
                "delay_min": delay,
                "eligible": eligible,
                "wallet_credit_inr": credit,
                "reason": reason,
                "policy_reference": "P01",
                "note": (
                    "Policy states that eligible credits are added "
                    "automatically within 24 hours."
                ),
            },
        }

    except Exception as exc:
        return {
            "status": "error",
            "tool": "check_delay_compensation",
            "error": str(exc),
        }


def predict_refund_risk(order_id):
    """Predict refund risk using the trained v2 model."""
    try:
        prediction = predict_order_risk(order_id)

        return {
            "status": "success",
            "tool": "predict_refund_risk",
            "data": prediction,
            "note": (
                "High-risk orders require human review under policy P12. "
                "This prediction does not approve or reject a refund."
            ),
        }

    except Exception as exc:
        return {
            "status": "error",
            "tool": "predict_refund_risk",
            "error": str(exc),
        }


def search_policy(query):
    """Search the policy handbook using the existing RAG pipeline."""
    try:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("A non-empty policy question is required.")

        result = search_policy_answer(query)

        return {
            "status": "success",
            "tool": "search_policy",
            "data": {
                "query": query.strip(),
                "answer": result["answer"],
                "top1_score": round(result["top1_score"], 6),
                "sufficient": result["sufficient"],
                "policy_reference": (
                    result["retrieved"][0]["policy_id"]
                    if result["sufficient"] and result["retrieved"]
                    else None
                ),
                "top_results": [
                    {
                        "chunk_id": item["chunk_id"],
                        "policy_id": item["policy_id"],
                        "policy_ids": item.get("policy_ids", []),
                        "text": item["text"],
                        "score": round(float(item["score"]), 6),
                    }
                    for item in result["retrieved"][:3]
                ],
            },
        }

    except Exception as exc:
        return {
            "status": "error",
            "tool": "search_policy",
            "error": str(exc),
        }


# The agent can discover and invoke these four tools by name.
TOOL_REGISTRY = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}


def execute_tool(tool_name, tool_input):
    """Safely execute a registered tool using dictionary input."""
    if tool_name not in TOOL_REGISTRY:
        return {
            "status": "error",
            "tool": str(tool_name),
            "error": f"Unknown tool: {tool_name}",
        }

    if not isinstance(tool_input, dict):
        return {
            "status": "error",
            "tool": tool_name,
            "error": "Tool input must be a dictionary.",
        }

    try:
        return TOOL_REGISTRY[tool_name](**tool_input)
    except TypeError as exc:
        return {
            "status": "error",
            "tool": tool_name,
            "error": f"Invalid tool arguments: {exc}",
        }


if __name__ == "__main__":
    test_order_id = "ORD000266"

    print("========== SWIGGY CARE TOOLS TEST ==========")

    for tool_name, tool_input in [
        ("get_order_details", {"order_id": test_order_id}),
        ("check_delay_compensation", {"order_id": test_order_id}),
        ("predict_refund_risk", {"order_id": test_order_id}),
        ("search_policy", {"query": "What compensation applies for late delivery?"}),
    ]:
        print(f"\n--- {tool_name} ---")
        print(execute_tool(tool_name, tool_input))
