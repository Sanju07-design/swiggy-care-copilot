# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is a single Python repository demonstrating a synthetic food-delivery customer-care workflow: refund-risk prediction, ticket triage, policy retrieval, a tool-using agent with conversation memory, and a localhost FastAPI service.

**Data and policy notice:** All order and ticket records are synthetic. The policy handbook is illustrative assignment content, not an official Swiggy policy document. No real customer data or external LLM API is used.

## Setup

Recorded environment: Python 3.9.6, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, XGBoost 2.1.4, PyTorch 2.2.2 (CPU), sentence-transformers 3.4.1, transformers 4.49.0, FastAPI 0.115.8, Uvicorn 0.34.0 and pytest 8.4.2.

On macOS, install OpenMP before XGBoost:

```bash
brew install libomp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first MiniLM use downloads `sentence-transformers/all-MiniLM-L6-v2` from the public model hub. It then runs locally without a key or paid service.

## How to reproduce

Run every command from the repository root in this order. Model and report generation can take several minutes on a laptop CPU.

```bash
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.segments
python -m src.train
python -m src.text
python -m src.build_text_report
python -m src.rag
python -m src.evaluate_agent
python -m src.build_submission_summary
python -m pytest -q
```

To capture the required real localhost request/response pairs and batch benchmark, start the API in Terminal 1 and run the evidence script in Terminal 2:

```bash
# Terminal 1
uvicorn app:app --host 127.0.0.1 --port 8000

# Terminal 2
python -m src.capture_api_evidence
```

The script records three requests for each assignment POST endpoint, including invalid payloads, and refreshes `docs/api_log.md` with measured response times. It also measures 100 single predictions and a batch of all 4,000 cleaned orders.

Start the local API:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

The service is local-only. Interactive documentation is at `http://127.0.0.1:8000/docs`. Do not deploy it for this assignment.

## Repository layout

| Path | Purpose |
|---|---|
| `src/generate_data.py` | Deterministic synthetic data generator |
| `src/data.py`, `src/features.py` | Audit, cleaning and feature engineering |
| `src/segments.py`, `src/train.py`, `src/predict.py` | Customer segmentation, refund-risk training and inference |
| `src/text.py`, `src/text_preprocessing.py`, `src/text_inference.py` | Ticket cleaning, TF-IDF and MiniLM classifiers |
| `src/rag.py`, `src/llm.py` | Policy chunking, retrieval, prompt building and deterministic mock LLM |
| `src/tools.py`, `src/memory.py`, `src/agent.py` | Agent tools, conversation memory and agent loop |
| `app.py` | FastAPI endpoints |
| `data/raw/` | Generated source data; do not edit manually |
| `data/processed/` | Derived data, embeddings and evaluation outputs |
| `models/` | Serialized models and model registry |
| `prompts/` | Static agent prompt |
| `docs/` | Text reports, API examples, benchmarks and logs |
| `tests/` | Automated regression and API tests |

## Versions used

The package versions are pinned in `requirements.txt`. The current audit records Python 3.9.6, NumPy 1.26.4 and pandas 2.2.3 in `docs/data_audit.md`. The committed generator output contains 4,080 raw order rows (80 exact duplicates), 900 tickets and 12 policy sections. The committed raw file is the source of truth if library-version differences change generated counts.

## Results summary

The values below are regenerated from the committed evaluation CSVs. They are synthetic held-out assignment results, not estimates of live Swiggy performance.

| Part | Model or method | Metric | Result |
|---|---|---|---:|
| B | XGBoost Tuned (v2) | Five-fold training CV ROC-AUC | 0.7676 ± 0.0290 |
| B | XGBoost Tuned (v2) | Test ROC-AUC | 0.7804 |
| B | XGBoost Tuned (v2) | Test PR-AUC | 0.4715 |
| B | XGBoost Tuned (v2) | Test F1 | 0.3467 |
| C | TF-IDF + Logistic Regression | Test macro-F1 | 0.9555 |
| C | MiniLM + PyTorch MLP | Test macro-F1 | 0.9779 |
| D | Section semantic retrieval | Hit@1 / Hit@3 | 10/12 / 11/12 |
| D | Fixed-size semantic retrieval | Hit@1 / Hit@3 | 10/12 / 11/12 |
| D | Keyword baseline | Hit@1 / Hit@3 | 6/12 / 9/12 |
| D | Hybrid answer evaluation | Correct in-scope / refused out-of-scope | 12/12 / 3/3 |
| E | Curated agent scenarios | Passed | 8/8 |

Detailed metric tables and evaluation outputs are in `docs/modelling_report.md`, `docs/text_report.md`, `docs/rag_report.md` and `docs/agent_report.md`.

## Model card

**Intended use:** Prioritise orders for proactive care review and support internal ticket triage. The model predicts the synthetic `refund_requested` label; it does not determine refund validity, fraud or customer intent.

**Data:** 4,000 unique synthetic order rows from the supplied deterministic generator. The target prevalence is approximately 10.675%. This dataset is not representative evidence about real customers or real operations.

**Model and metrics:** XGBoost Tuned v2, selected by five-fold stratified training CV ROC-AUC (0.7676 ± 0.0290). Held-out test ROC-AUC is 0.7804, PR-AUC 0.4715 and F1 0.3467 at threshold 0.50. Threshold selection uses the test set as explicitly required by the assignment; threshold-dependent metrics are therefore optimistic and a separate validation set is needed before operational use.

**Fairness findings:** On the held-out test split, Metro has 634 orders and 67 positive cases; Tier-2 has 166 orders and 18 positive cases. Predicted-high-risk shares are 23.97% and 37.95%; precision is 25.00% and 22.22%; recall is 56.72% and 77.78%. The absolute gaps are 13.98 percentage points for predicted-risk share, 2.78 points for precision and 21.06 points for recall. The predicted-risk-share and recall gaps are material and are not acceptable for automated decisions; the precision gap is comparatively small. Tier-2 positive support is small, so these estimates are indicative only.

**Known limitations:** Synthetic data; target is refund request rather than refund correctness; class imbalance; test-set threshold selection; all-row customer clustering as a stated simplification; small subgroup sample sizes; no live drift or production validation.

**Human oversight:** A high-risk prediction must trigger human review. It must never automatically reject a refund or alter a customer's account. Policy P12 requires human review of high-risk orders.

## Monitoring and retraining

The following are proposed operational triggers, not signals measured by this offline assignment:

| Signal | Monitoring method | Trigger to investigate and retrain |
|---|---|---|
| Refund-request prevalence | Weekly positive-label rate | More than 2 percentage points away from the training baseline (10.675%) for two consecutive weeks |
| Delivery-delay distribution | Weekly median and 95th percentile of delay_min | 95th percentile shifts by more than 20% from the training baseline for two weeks |
| Ticket category mix | Weekly category proportions / population stability index | PSI above 0.20 or any category share shifts by more than 5 percentage points |
| Predictive quality | Monthly labelled holdout PR-AUC and recall | PR-AUC falls by more than 10% relative to the validated baseline, or recall falls below an agreed service target |
| Group performance | Monthly precision, recall and predicted-risk share by city tier | A group gap widens by more than 5 percentage points or a group's recall falls below the agreed review target |

A trigger starts investigation and a controlled retraining/evaluation process; it does not automatically replace the champion. Compare candidates against the current model, review subgroup outcomes, obtain human approval and retain a rollback artefact.

## Versioning

The assignment requires one public GitHub repository containing code, generated raw data, processed data, serialized models and text reports, so these artefacts are committed here. Git is appropriate for source code, tests, prompts, requirements, small configuration files and Markdown evidence. Large derived datasets, embedding matrices and binary models are better managed with DVC or an equivalent data/model registry in a production workflow, because Git diffs do not describe their contents efficiently.

A model cannot be reproduced from code alone: the exact raw-data version, preprocessing rules, train/test split, dependency versions, random seeds, feature schema, hyperparameters and training environment must also be preserved. The model registry and reports record experiment metadata; the committed synthetic source files allow the assignment pipeline to be regenerated.

## Responsible AI checklist

| Checklist item | Status | Evidence or limitation |
|---|---|---|
| Data representativeness | Not met | Data are synthetic; see `docs/data_audit.md` and model-card limitations. |
| Missing data and outliers handled | Met | `docs/data_audit.md`: median imputation, IQR flagging and retention of outliers. |
| Bias evaluated on all available groups | Met | `data/processed/fairness_by_city_tier.csv` and `docs/modelling_report.md` compare Metro and Tier-2; no other demographic attributes exist in the synthetic data. |
| Stability under cross-validation | Met | Five-fold stratified CV results in `docs/modelling_report.md`. |
| Explainability | Met | Feature and permutation-importance analysis in `docs/modelling_report.md`; the model is a prioritisation aid. |
| Privacy | Met for this synthetic demo | No real personal data or API keys; request logs exclude message bodies. |
| Human oversight for high-risk decisions | Met as a design rule | P12 and the model card require human review; no automatic refund rejection is implemented. |
| Continuous monitoring | Not met | Proposed signals and triggers are documented above; live monitoring is not implemented. |

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and model version |
| POST | `/predict-risk` | Risk prediction from a cleaned order record |
| POST | `/triage` | Ticket category and confidence |
| POST | `/ask` | Agent answer and trace using a session ID |
| POST | `/search_policy` | Direct policy retrieval utility |
| POST | `/chat` | Backward-compatible session chat route |
| DELETE | `/sessions/{session_id}` | Clear an in-memory session |

## Limitations

The agent uses explicit rule-based routing and a deterministic local mock LLM. Conversation memory is in-process and is lost when the server restarts. The API is intended for local demonstration only. No paid API, key, cloud deployment or external LLM is required.
