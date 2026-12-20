# API Evidence Capture

The assignment API contract is:

- `GET /health`: service status and active model version.
- `POST /predict-risk`: cleaned order record in; risk probability, decision threshold and high-risk flag out.
- `POST /triage`: ticket text in; category and confidence out.
- `POST /ask`: `message` and `session_id` in; session-aware agent answer and trace out.

Direct policy-only retrieval remains available at `POST /search_policy` with a `query` field. The backward-compatible `POST /chat` route is also retained.

To capture the required three real request/response pairs per POST endpoint, including one invalid request each, and the 100-call / 4,000-row timing benchmark:

1. Start the server in a separate terminal:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

2. From the repository root, run:

```bash
python -m src.capture_api_evidence
```

The script measures actual localhost responses and writes the full text evidence to `docs/api_log.md`. It also writes `data/processed/batch_predictions_4000.csv`. Do not replace measured durations with estimates.
