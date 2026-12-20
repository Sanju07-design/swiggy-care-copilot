
# Swiggy Care Copilot

An end-to-end customer support intelligence project combining machine learning, NLP, semantic retrieval, conversation memory, an agent workflow and FastAPI.

## 1. Features

- Refund-risk prediction using trained machine-learning models.
- Customer support ticket classification into six categories.
- Policy question answering using retrieval-augmented generation (RAG).
- Conversation history and MiniLM-based semantic memory.
- Four agent tools for order lookup, compensation, risk prediction and policy search.
- REST API with FastAPI, request validation and request logging.

## 2. Technology

| Component | Technology |
|---|---|
| Language | Python 3.9 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| NLP | NLTK, TF-IDF |
| Embeddings | Sentence Transformers, MiniLM |
| API | FastAPI, Uvicorn |
| Testing | Unittest, HTTPX |
| Version control | Git |

## 3. Setup

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the project pipeline

Execute these modules from the project root in dependency order:

```bash
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.rag
python -m src.evaluate_agent
```

## 5. Start the API

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

`http://127.0.0.1:8000/docs`

ReDoc documentation:

`http://127.0.0.1:8000/redoc`

## 6. API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Artefact health check |
| POST | `/predict_refund` | Predict refund risk |
| POST | `/classify_ticket` | Classify a support ticket |
| POST | `/search_policy` | Search the policy handbook |
| POST | `/chat` | Process a customer conversation |
| DELETE | `/sessions/{session_id}` | Clear conversation memory |

### Refund prediction example

```bash
curl -X POST http://127.0.0.1:8000/predict_refund \
-H "Content-Type: application/json" \
-d '{"order_id":"ORD000266"}'
```

### Ticket classification example

```bash
curl -X POST http://127.0.0.1:8000/classify_ticket \
-H "Content-Type: application/json" \
-d '{"ticket_text":"My refund has not been processed after seven days."}'
```

### Policy search example

```bash
curl -X POST http://127.0.0.1:8000/search_policy \
-H "Content-Type: application/json" \
-d '{"query":"How long does a UPI refund take after approval?"}'
```

### Chat example

```bash
curl -X POST http://127.0.0.1:8000/chat \
-H "Content-Type: application/json" \
-d '{"session_id":"customer-001","message":"My last order ID is ORD000266."}'
```

Use the same session ID for subsequent messages to retain conversation context.

## 7. Agent architecture

The agent follows four stages:

1. Perceive - identifies the customer request and relevant order context.
2. Reason - selects the appropriate tools.
3. Act - executes the selected tools.
4. Observe - reviews tool results and prepares the response.

The four tools are:

- `get_order_details`
- `check_delay_compensation`
- `predict_refund_risk`
- `search_policy`

Each trace entry contains `thought`, `action`, `action_input` and `observation`.

## 8. Conversation memory

The memory module supports:

- Complete conversation-turn history.
- Customer name, city and last order ID extraction.
- MiniLM embedding-based semantic recall.
- Top-two memory retrieval by default.
- A maximum 150-token memory context budget.

Memory is currently stored in the running application process and is not persisted across server restarts.

## 9. Testing

Run the API tests:

```bash
python -m unittest discover -s tests -v
```

Run the agent evaluation:

```bash
python -m src.evaluate_agent
```

The agent evaluation executes a 12-message scripted conversation and eight independent test scenarios.

## 10. Generated reports and artefacts

Project reports are available in `docs/`:

- `data_audit.md`
- `eda_findings.md`
- `segmentation_report.md`
- `modelling_report.md`
- `text_report.md`
- `rag_report.md`
- `agent_report.md`
- `api_log.md`

Agent evaluation artefacts:

- `data/processed/agent_scripted_session.csv`
- `data/processed/agent_scripted_trace.json`
- `data/processed/agent_evaluation.csv`

## 11. API request logging

API request metadata is recorded in `docs/api_log.md`.

The log includes UTC timestamps, request IDs, HTTP methods, endpoint paths, response statuses and request durations. Customer message bodies are excluded.

## 12. Limitations

- The project uses synthetic order and ticket datasets.
- The policy handbook is a sample project dataset, not an official Swiggy policy document.
- The LLM is a deterministic local mock and does not call an external LLM API.
- Agent intent routing is rule-guided.
- Conversation memory is in-process and is lost after application restarts.
- Refund-risk predictions do not approve or reject refunds.
- The agent evaluation uses eight curated scenarios and does not establish general production accuracy.
- The API is intended for local demonstration, not production deployment.
