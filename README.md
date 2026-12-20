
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

## 13. Project Overview

Swiggy Care Copilot combines machine learning, NLP, RAG, conversation memory and an AI-agent workflow.

Its five capabilities are refund-risk prediction, ticket classification, policy question answering, multi-turn customer support and REST API access.

**Dataset notice:** This academic project uses synthetic datasets and an illustrative policy handbook, not official Swiggy data or policies.

## 14. Repository Structure

- `src/` - Data preparation, feature engineering, modelling, classification, RAG, memory, tools and agent.
- `data/` - Raw and processed datasets.
- `models/` - Trained models and vector stores.
- `docs/` - Evaluation reports, API examples and benchmarks.
- `tests/` - Automated API tests.
- `prompts/` - Agent system prompt.
- `app.py` - FastAPI application.

## 15. Results Summary

**Refund-risk model:** XGBoost Tuned (v2), selected using five-fold cross-validation ROC-AUC.

| Metric | Result |
|---|---:|
| CV ROC-AUC | 0.7676 |
| Test ROC-AUC | 0.7804 |
| Test PR-AUC | 0.4715 |
| Accuracy | 0.7550 |
| Precision | 0.2419 |
| Recall | 0.6118 |
| F1-score | 0.3467 |

**Ticket classification:**
- TF-IDF Logistic Regression accuracy: 95.00%.
- MiniLM + MLP accuracy: 97.78%.

**Policy retrieval and agent:**
- Hybrid policy evaluation: 12/12 in-scope questions passed.
- Out-of-scope refusal: 3/3 passed.
- Agent scenarios: 8/8 passed.
- API tests: 16/16 passed.

See the detailed reports in `docs/`.

## 16. Model Card

| Attribute | Description |
|---|---|
| Model | XGBoost Tuned |
| Version | v2 |
| Task | Binary classification |
| Target | `refund_requested` |
| Dataset | Synthetic order data |
| Features | 33 |
| Selection | Five-fold CV ROC-AUC |
| CV ROC-AUC | 0.7676 |
| Test ROC-AUC | 0.7804 |
| Test PR-AUC | 0.4715 |
| Threshold | 0.50 |

Intended use is customer-care prioritisation. The model must not automatically approve or reject refunds. Human review remains necessary.

## 17. Model Versioning

- v1: Logistic Regression L2 baseline.
- v2: XGBoost Tuned champion model.

Model artefacts are stored in `models/`, with selection details in `models/model_registry.md`.

## 18. Monitoring and Retraining

Future monitoring should track data quality, refund prevalence, precision, recall, PR-AUC, ROC-AUC, threshold costs and performance across customer groups.

Candidate models should be evaluated against the current champion, approved before deployment and supported by a rollback plan.

Automated production monitoring and retraining are not implemented.

## 19. Responsible AI Considerations

- Predictions support decisions; they do not make final refund decisions.
- High-risk cases require human review.
- The prediction API does not accept the target field `refund_requested`.
- Policy answers use retrieved sample policy content.
- Out-of-scope questions are refused when retrieval is insufficient.
- API logs capture request metadata rather than message bodies.
- Fairness metrics are evaluated across city tiers.
- Synthetic data and curated evaluations do not establish production performance.

The agent uses a deterministic local mock LLM. The project is an academic demonstration, not a production customer-support system.
