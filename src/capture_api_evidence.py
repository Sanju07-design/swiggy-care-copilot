"""Capture real localhost API examples and the Part F inference benchmark.

Start the server in another terminal with:
    uvicorn app:app --host 127.0.0.1 --port 8000
Then run:
    python -m src.capture_api_evidence
"""

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from src.predict import predict_one, predict_batch

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"
ORDERS_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
OUTPUT_CSV = ROOT / "data" / "processed" / "batch_predictions_4000.csv"
REPORT_PATH = ROOT / "docs" / "api_log.md"


def timed_request(client, method, path, payload):
    start = time.perf_counter()
    response = client.request(method, path, json=payload)
    elapsed_ms = (time.perf_counter() - start) * 1000
    try:
        body = response.json()
    except ValueError:
        body = {"raw_text": response.text}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request_id": response.headers.get("X-Request-ID", "missing"),
        "method": method,
        "path": path,
        "request": payload,
        "status": response.status_code,
        "response": body,
        "duration_ms": elapsed_ms,
    }


def main():
    if not ORDERS_PATH.exists():
        raise FileNotFoundError("Run python -m src.data first.")
    orders = pd.read_csv(ORDERS_PATH)
    if len(orders) != 4000:
        raise AssertionError(f"Expected 4000 cleaned orders, found {len(orders)}.")

    sample = orders.iloc[0].drop(labels=["refund_requested"]).to_dict()
    second = orders.iloc[1].drop(labels=["refund_requested"]).to_dict()

    requests = [
        ("POST", "/predict-risk", sample),
        ("POST", "/predict-risk", second),
        ("POST", "/predict-risk", {k: v for k, v in sample.items() if k != "customer_id"}),
        ("POST", "/triage", {"ticket_text": "My refund has not arrived after seven days."}),
        ("POST", "/triage", {"ticket_text": "The app freezes whenever I open the cart."}),
        ("POST", "/triage", {"ticket_text": "   "}),
        ("POST", "/ask", {"message": "How long does a UPI refund take after approval?", "session_id": "evidence-upi"}),
        ("POST", "/ask", {"message": "Can I use two promo codes?", "session_id": "evidence-promo"}),
        ("POST", "/ask", {"message": "   ", "session_id": "evidence-invalid"}),
    ]

    with httpx.Client(base_url=BASE_URL, timeout=120.0) as client:
        health_start = time.perf_counter()
        health = client.get("/health")
        health_duration_ms = (time.perf_counter() - health_start) * 1000
        if health.status_code != 200:
            raise RuntimeError(f"API health check failed: {health.status_code} {health.text}")
        health_log = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request_id": health.headers.get("X-Request-ID", "missing"),
            "method": "GET",
            "path": "/health",
            "status": health.status_code,
            "duration_ms": health_duration_ms,
        }
        results = [timed_request(client, method, path, payload) for method, path, payload in requests]

    # 100 independent single-order measurements.
    one_order = sample
    single_durations = []
    for _ in range(100):
        start = time.perf_counter()
        predict_one(one_order, version="v2")
        single_durations.append((time.perf_counter() - start) * 1000)
    avg_single_ms = statistics.mean(single_durations)

    # Batch all 4,000 cleaned records; predict_batch performs its 20-row
    # pre-write consistency assertion internally.
    start = time.perf_counter()
    batch_result = predict_batch(ORDERS_PATH, OUTPUT_CSV, version="v2")
    batch_total_ms = (time.perf_counter() - start) * 1000
    batch_per_order_ms = batch_total_ms / len(batch_result)

    lines = [
        "# Part F - API Request and Performance Evidence",
        "",
        "## Server command",
        "",
        "The server was started locally in a separate terminal using:",
        "",
        "\`\`\`bash",
        "uvicorn app:app --host 127.0.0.1 --port 8000",
        "\`\`\`",
        "",
        "The following request/response pairs and durations were captured by "
        "\`src/capture_api_evidence.py\` against the running localhost server. "
        "Request bodies are shown here for the assignment; the application request log "
        "continues to store metadata only.",
        "",
        "## API Request Log",
        "",
        "Operational request metadata is appended below by the FastAPI middleware; "
        "request bodies are deliberately excluded from this operational log.",
        "",
        "| UTC timestamp | Request ID | Method | Path | Status | Duration (ms) |",
        "|---|---|---|---|---:|---:|",
    ]

    request_log_rows = [health_log] + results
    for item in request_log_rows:
        lines.append(
            f"| {item['timestamp_utc']} | {item['request_id']} | "
            f"{item['method']} | {item['path']} | {item['status']} | "
            f"{item['duration_ms']:.2f} |"
        )
    lines.append("")

    if any(item["request_id"] == "missing" for item in request_log_rows):
        raise AssertionError("API middleware did not return X-Request-ID for every captured request.")

    for path in ("/predict-risk", "/triage", "/ask"):
        lines += [f"## {path}", ""]
        for index, item in enumerate([x for x in results if x["path"] == path], start=1):
            lines += [
                f"### Request {index} - HTTP {item['status']} - {item['duration_ms']:.2f} ms",
                "",
                "**Request JSON**",
                "",
                "\`\`\`json",
                json.dumps(item["request"], indent=2, ensure_ascii=False),
                "\`\`\`",
                "",
                "**Response JSON**",
                "",
                "\`\`\`json",
                json.dumps(item["response"], indent=2, ensure_ascii=False),
                "\`\`\`",
                "",
            ]

    lines += [
        "## Batch versus real-time prediction",
        "",
        "| Mode | Calls / records | Total or average time (ms) | Per-order time (ms) |",
        "|---|---:|---:|---:|",
        f"| Real-time predict_one | 100 calls | {avg_single_ms:.3f} average | {avg_single_ms:.3f} average |",
        f"| Batch predict_batch | {len(batch_result)} orders | {batch_total_ms:.3f} total | {batch_per_order_ms:.3f} |",
        "",
        "The batch inference function checks the first 20 in-memory probabilities "
        "against independent predict_one calls with an absolute tolerance of 1e-9 "
        "before it writes the output CSV.",
        "",
        "- Batch mode: use for nightly scans that rank all unreviewed orders for proactive care outreach.",
        "- Batch mode: use for bulk reconciliation after a delivery or payment incident because many orders are evaluated together.",
        "- Real-time predict_one: use when a care agent opens one order during a live conversation and needs an immediate risk estimate.",
        "- Real-time predict_one: use for an individual incoming order where waiting for the next batch would delay human review.",
        "",
        f"Batch output: \`{OUTPUT_CSV.relative_to(ROOT)}\`.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("Captured", len(results), "real API calls.")
    print("Average predict_one:", round(avg_single_ms, 3), "ms.")
    print("predict_batch:", round(batch_total_ms, 3), "ms total for", len(batch_result), "orders.")
    print("Updated", REPORT_PATH)


if __name__ == "__main__":
    main()
