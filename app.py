"""FastAPI service for the Swiggy Care Copilot."""

from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import SwiggyCareAgent
from src.memory import ConversationMemory
from src.predict import predict_one, predict_order_risk, load_model
from src.rag import answer as search_policy_answer
from src.text_inference import classify_ticket_details


ROOT = Path(__file__).resolve().parent
API_LOG_PATH = ROOT / "docs" / "api_log.md"

LOG_LOCK = Lock()
SESSION_LOCK = Lock()
SESSION_AGENTS = {}
SESSION_MEMORY = {}

app = FastAPI(
    title="Swiggy Care Copilot API",
    description=(
        "API for refund-risk prediction, ticket classification, "
        "policy retrieval and AI-assisted customer care."
    ),
    version="1.0.0",
)


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderRiskRequest(StrictRequest):
    order_id: str = Field(min_length=1, max_length=64)

    @field_validator("order_id")
    @classmethod
    def clean_order_id(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("order_id cannot be blank.")
        return value


class CleanedOrderRiskRequest(StrictRequest):
    """A cleaned order record; refund_requested is deliberately excluded."""

    order_id: str = Field(min_length=1, max_length=64)
    customer_id: str = Field(min_length=1, max_length=64)
    order_date: str = Field(min_length=1, max_length=32)
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1, max_length=100)
    city_tier: str = Field(min_length=1, max_length=50)
    cuisine_category: str = Field(min_length=1, max_length=100)
    membership_level: str = Field(min_length=1, max_length=50)
    payment_mode: str = Field(min_length=1, max_length=50)
    weather: str = Field(min_length=1, max_length=50)
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool

    @field_validator(
        "order_id",
        "customer_id",
        "order_date",
        "city",
        "city_tier",
        "cuisine_category",
        "membership_level",
        "payment_mode",
        "weather",
    )
    @classmethod
    def strip_required_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value


class TicketRequest(StrictRequest):
    ticket_text: str = Field(min_length=1, max_length=5000)

    @field_validator("ticket_text")
    @classmethod
    def clean_ticket_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("ticket_text cannot be blank.")
        return value


class PolicyRequest(StrictRequest):
    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def clean_query(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("query cannot be blank.")
        return value


class ChatRequest(StrictRequest):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )

    @field_validator("message")
    @classmethod
    def clean_message(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("message cannot be blank.")
        return value

    @field_validator("session_id")
    @classmethod
    def clean_session_id(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("session_id cannot be blank.")
        return value


def _write_api_log(method, path, status_code, duration_ms, request_id):
    """Append request metadata to the Markdown API log."""
    API_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    safe_path = path.replace("|", "%7C")
    row = (
        f"| {timestamp} | {request_id} | {method} | {safe_path} "
        f"| {status_code} | {duration_ms:.2f} |\n"
    )

    with LOG_LOCK:
        if not API_LOG_PATH.exists() or API_LOG_PATH.stat().st_size == 0:
            API_LOG_PATH.write_text(
                "# API Request Log\n\n"
                "Request bodies and customer messages are intentionally "
                "not stored in this log.\n\n"
                "| UTC timestamp | Request ID | Method | Path "
                "| Status | Duration (ms) |\n"
                "|---|---|---|---|---:|---:|\n",
                encoding="utf-8",
            )

        with API_LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(row)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log API request metadata and attach a request ID to each response."""
    request_id = str(uuid4())
    start_time = perf_counter()

    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        duration_ms = (perf_counter() - start_time) * 1000
        _write_api_log(
            request.method,
            request.url.path,
            500,
            duration_ms,
            request_id,
        )
        raise

    duration_ms = (perf_counter() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id

    # Avoid logging interactive documentation and static OpenAPI requests.
    if request.url.path not in ("/docs", "/redoc", "/openapi.json"):
        _write_api_log(
            request.method,
            request.url.path,
            status_code,
            duration_ms,
            request_id,
        )

    return response


def _get_agent(session_id):
    """Return the session agent backed by its one dictionary-held Memory."""
    with SESSION_LOCK:
        if session_id not in SESSION_MEMORY:
            SESSION_MEMORY[session_id] = ConversationMemory()
        if (
            session_id not in SESSION_AGENTS
            or SESSION_AGENTS[session_id].memory is not SESSION_MEMORY[session_id]
        ):
            SESSION_AGENTS[session_id] = SwiggyCareAgent(
                memory=SESSION_MEMORY[session_id]
            )
        return SESSION_AGENTS[session_id]


@app.get("/", tags=["System"])
def root():
    """Return basic service information."""
    return {
        "service": "Swiggy Care Copilot API",
        "version": app.version,
        "status": "running",
        "documentation": "/docs",
        "health_check": "/health",
    }


@app.get("/health", tags=["System"])
def health_check():
    """Check availability of the API's required local artefacts."""
    artefacts = {
        "refund_risk_model": (
            ROOT / "models" / "refund_risk_v2.joblib"
        ).exists(),
        "ticket_classifier": (
            ROOT / "models" / "ticket_tfidf_model.joblib"
        ).exists(),
        "policy_vector_store": (
            ROOT / "data" / "processed" / "policy_section_vectors.csv"
        ).exists(),
        "orders_dataset": (
            ROOT / "data" / "processed" / "orders_clean.csv"
        ).exists(),
    }

    all_available = all(artefacts.values())

    return {
        "status": "ok" if all_available else "degraded",
        "service": "Swiggy Care Copilot API",
        "model_version": load_model("v2").get("version", "v2"),
        "artefacts": artefacts,
    }


@app.post("/predict_refund", tags=["Prediction"])
@app.post("/predict-refund", tags=["Prediction"], include_in_schema=False)
def predict_refund(request: OrderRiskRequest):
    """Predict refund risk for an existing order."""
    try:
        result = predict_order_risk(request.order_id)
        return {
            "status": "success",
            "prediction": result,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict-risk", tags=["Prediction"])
def predict_cleaned_order_risk(request: CleanedOrderRiskRequest):
    """Predict refund risk from a cleaned order record."""
    try:
        result = predict_one(request.model_dump(), version="v2")
        return {
            "status": "success",
            "prediction": result,
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/triage", tags=["Ticket Classification"])
@app.post("/classify_ticket", tags=["Ticket Classification"])
@app.post(
    "/classify-ticket",
    tags=["Ticket Classification"],
    include_in_schema=False,
)
def ticket_classification(request: TicketRequest):
    """Classify a customer support ticket."""
    try:
        result = classify_ticket_details(request.ticket_text)
        return {
            "status": "success",
            "classification": result,
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/search_policy", tags=["Policy RAG"])
@app.post("/search-policy", tags=["Policy RAG"], include_in_schema=False)
def policy_search(request: PolicyRequest):
    """Search the policy handbook and return a grounded answer."""
    try:
        result = search_policy_answer(request.query)
        return {
            "status": "success",
            "policy_answer": result["answer"],
            "sufficient": result["sufficient"],
            "top1_score": round(result["top1_score"], 6),
            "policy_reference": (
                result["retrieved"][0]["policy_id"]
                if result["sufficient"] and result["retrieved"]
                else None
            ),
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/ask", tags=["Customer Care Agent"])
def ask_agent(request: ChatRequest):
    """Run the session-aware care agent using the assignment /ask contract."""
    try:
        agent = _get_agent(request.session_id)
        result = agent.process_message(request.message)
        return {
            "status": "success",
            "session_id": request.session_id,
            "answer": result["response"],
            "trace": result["trace"],
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/chat", tags=["Customer Care Agent"])
def chat(request: ChatRequest):
    """Process a customer message using a session-aware care agent."""
    try:
        agent = _get_agent(request.session_id)
        result = agent.process_message(request.message)

        return {
            "status": "success",
            "session_id": request.session_id,
            "response": result["response"],
            "stages": result["stages"],
            "tool_results": result["tool_results"],
            "customer_facts": result["customer_facts"],
            "trace": result["trace"],
        }
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.delete("/sessions/{session_id}", tags=["Customer Care Agent"])
def clear_session(session_id: str):
    """Clear the conversation memory associated with a session."""
    with SESSION_LOCK:
        existed = (
            session_id in SESSION_MEMORY
            or session_id in SESSION_AGENTS
        )
        SESSION_AGENTS.pop(session_id, None)
        SESSION_MEMORY.pop(session_id, None)

    if not existed:
        raise HTTPException(
            status_code=404,
            detail="Session not found.",
        )

    return {
        "status": "success",
        "session_id": session_id,
        "message": "Conversation session cleared.",
    }
