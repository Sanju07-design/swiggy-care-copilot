"""Run the 12-message scripted session and eight agent evaluations."""

import csv
import json
from pathlib import Path

from src.agent import SwiggyCareAgent
from src.memory import ConversationMemory, MAX_CONTEXT_TOKENS


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "docs" / "agent_report.md"

SESSION_CSV = PROCESSED / "agent_scripted_session.csv"
TRACE_JSON = PROCESSED / "agent_scripted_trace.json"
EVALUATION_CSV = PROCESSED / "agent_evaluation.csv"


SCRIPTED_MESSAGES = [
    "My name is Sanjay Loganathan. I live in Chennai. My last order ID is ORD000266.",
    "Can you show me the delivery details for my last order?",
    "Was my last order late, and am I eligible for delay compensation?",
    "Will the eligible wallet credit be added automatically?",
    "How long does a UPI refund take after approval?",
    "Can you check the refund risk for order ORD000266?",
    "Why does a high-risk refund need human review?",
    "What happens if my care ticket remains unresolved for 48 hours?",
    "What is the reporting window for missing or wrong items?",
    "How quickly should I report cold or stale food?",
    "What benefits do Gold members get when contacting customer care?",
    "Please recap the delay compensation and refund risk findings for ORD000266.",
]


def run_scripted_session():
    """Run 12 customer messages using one continuous memory instance."""
    memory = ConversationMemory()
    agent = SwiggyCareAgent(memory=memory)

    session_rows = []
    full_trace = []

    print("\n========== 12-MESSAGE SCRIPTED SESSION ==========")

    for turn_number, message in enumerate(SCRIPTED_MESSAGES, start=1):
        result = agent.process_message(message)

        tools_used = list(result["tool_results"].keys())

        print(f"\nTURN {turn_number}")
        print("CUSTOMER:", message)
        print("ASSISTANT:", result["response"])
        print("TOOLS:", tools_used)

        session_rows.append({
            "turn": turn_number,
            "customer_message": message,
            "assistant_response": result["response"],
            "tools_used": ", ".join(tools_used),
        })

        full_trace.append({
            "turn": turn_number,
            "customer_message": message,
            "assistant_response": result["response"],
            "trace": result["trace"],
            "tool_results": result["tool_results"],
        })

    with SESSION_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "turn",
                "customer_message",
                "assistant_response",
                "tools_used",
            ],
        )
        writer.writeheader()
        writer.writerows(session_rows)

    TRACE_JSON.write_text(
        json.dumps(full_trace, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return session_rows, full_trace, memory.get_facts()


def scenario_policy_refund():
    agent = SwiggyCareAgent(memory=ConversationMemory())

    result = agent.process_message(
        "How long does a UPI refund take after approval?"
    )

    response = result["response"]

    passed = (
        "2 to 3 business days" in response
        and response.endswith("[P02]")
        and "[MEMORY]" not in response
    )

    return passed, {
        "response": response,
        "tools": list(result["tool_results"].keys()),
    }


def scenario_delay_compensation():
    memory = ConversationMemory()
    memory.add_turn("user", "My last order ID is ORD000266.")

    agent = SwiggyCareAgent(memory=memory)

    result = agent.process_message(
        "Can you check my last order's delay and compensation?"
    )

    response = result["response"]
    compensation = result["tool_results"].get(
        "check_delay_compensation", {}
    )

    data = compensation.get("data", {})

    passed = (
        "104 minutes" in response
        and "₹100" in response
        and data.get("wallet_credit_inr") == 100
        and data.get("policy_reference") == "P01"
    )

    return passed, {
        "response": response,
        "compensation_data": data,
    }


def scenario_refund_risk():
    agent = SwiggyCareAgent(memory=ConversationMemory())

    result = agent.process_message(
        "Check refund risk for order ORD000266."
    )

    prediction_result = result["tool_results"].get(
        "predict_refund_risk", {}
    )
    prediction = prediction_result.get("data", {})

    passed = (
        prediction_result.get("status") == "success"
        and prediction.get("risk_level") == "HIGH"
        and prediction.get("refund_risk_probability", 0) > 0.7
        and "human review" in result["response"].lower()
    )

    return passed, {
        "prediction": prediction,
        "response": result["response"],
    }


def scenario_missing_order():
    agent = SwiggyCareAgent(memory=ConversationMemory())

    result = agent.process_message(
        "Can you check my order delivery status?"
    )

    passed = (
        "Please share your order ID" in result["response"]
        and not result["tool_results"]
    )

    return passed, {
        "response": result["response"],
        "tools": list(result["tool_results"].keys()),
    }


def scenario_unknown_order():
    agent = SwiggyCareAgent(memory=ConversationMemory())

    result = agent.process_message(
        "Check the delivery status of order ORD999999."
    )

    tool_result = result["tool_results"].get(
        "get_order_details", {}
    )

    passed = (
        tool_result.get("status") == "error"
        and "could not retrieve that order" in result["response"].lower()
    )

    return passed, {
        "tool_result": tool_result,
        "response": result["response"],
    }


def scenario_out_of_scope():
    agent = SwiggyCareAgent(memory=ConversationMemory())

    result = agent.process_message(
        "What is the capital city of Australia?"
    )

    policy_result = result["tool_results"].get("search_policy", {})
    policy_data = policy_result.get("data", {})

    passed = (
        policy_result.get("status") == "success"
        and policy_data.get("sufficient") is False
        and result["response"] == "No policy found for this question."
    )

    return passed, {
        "response": result["response"],
        "policy_data": policy_data,
    }


def scenario_customer_fact_memory():
    memory = ConversationMemory()

    memory.add_turn(
        "user",
        "My name is Sanjay Loganathan. I live in Chennai. "
        "My last order ID is ORD000266.",
    )

    facts = memory.get_facts()

    passed = (
        facts.get("customer_name") == "Sanjay Loganathan"
        and facts.get("city") == "Chennai"
        and facts.get("last_order_id") == "ORD000266"
    )

    return passed, {
        "customer_facts": facts,
    }


def scenario_trace_and_token_limit():
    memory = ConversationMemory()
    agent = SwiggyCareAgent(memory=memory)

    agent.process_message(
        "My name is Sanjay Loganathan. I live in Chennai. "
        "My last order ID is ORD000266."
    )

    result = agent.process_message(
        "Can you check the delay and compensation for my last order?"
    )

    trace = result["trace"]

    required_keys = {
        "thought",
        "action",
        "action_input",
        "observation",
    }

    valid_trace = all(
        set(entry.keys()) == required_keys
        for entry in trace
    )

    context = memory.history_for_prompt(
        query="What is the customer's last order?",
        k=2,
        max_tokens=MAX_CONTEXT_TOKENS,
    )

    token_count = sum(
        memory.count_tokens(item["text"])
        for item in context
    )

    passed = (
        valid_trace
        and len(trace) >= 5
        and len(context) >= 1
        and token_count <= MAX_CONTEXT_TOKENS
    )

    return passed, {
        "trace_entries": len(trace),
        "trace_structure_valid": valid_trace,
        "memory_context_entries": len(context),
        "memory_context_tokens": token_count,
        "memory_token_limit": MAX_CONTEXT_TOKENS,
    }


SCENARIOS = [
    ("S01", "UPI refund policy retrieval", scenario_policy_refund),
    ("S02", "Late-delivery compensation", scenario_delay_compensation),
    ("S03", "Refund-risk prediction and human review", scenario_refund_risk),
    ("S04", "Missing order ID handling", scenario_missing_order),
    ("S05", "Unknown order handling", scenario_unknown_order),
    ("S06", "Out-of-scope policy refusal", scenario_out_of_scope),
    ("S07", "Customer fact extraction and memory", scenario_customer_fact_memory),
    ("S08", "Agent trace and memory token limit", scenario_trace_and_token_limit),
]


def run_evaluations():
    """Run eight independent scenarios and record actual outcomes."""
    rows = []

    print("\n========== EIGHT-SCENARIO EVALUATION ==========")

    for scenario_id, name, function in SCENARIOS:
        try:
            passed, details = function()
            status = "PASS" if passed else "FAIL"
            error = ""
        except Exception as exc:
            passed = False
            details = {}
            status = "FAIL"
            error = f"{type(exc).__name__}: {exc}"

        row = {
            "scenario_id": scenario_id,
            "scenario": name,
            "status": status,
            "passed": bool(passed),
            "error": error,
            "details": json.dumps(
                details,
                ensure_ascii=False,
                default=str,
            ),
        }

        rows.append(row)

        print(f"\n{scenario_id} - {name}: {status}")

        if error:
            print("ERROR:", error)
        else:
            print("DETAILS:", details)

    with EVALUATION_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scenario_id",
                "scenario",
                "status",
                "passed",
                "error",
                "details",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def write_report(session_rows, evaluation_rows, customer_facts):
    """Generate the Part E report from recorded execution results."""
    passed_count = sum(row["passed"] for row in evaluation_rows)
    total_count = len(evaluation_rows)

    lines = [
        "# Part E - Swiggy Care Copilot Agent Report",
        "",
        "## 1. Agent architecture",
        "",
        "The agent uses a Perceive -> Reason -> Act -> Observe workflow.",
        "It integrates four registered tools:",
        "",
        "1. `get_order_details` - retrieves order information.",
        "2. `check_delay_compensation` - checks P01 delay-credit eligibility.",
        "3. `predict_refund_risk` - calls the trained refund-risk model.",
        "4. `search_policy` - retrieves grounded policy answers using RAG.",
        "",
        "The deterministic local mock LLM generates policy-grounded answers. "
        "The agent does not call an external LLM API.",
        "",
        "## 2. Conversation memory",
        "",
        "The memory module stores complete conversation turns, extracts "
        "customer facts and supports MiniLM semantic recall.",
        "",
        f"- Prompt memory limit: {MAX_CONTEXT_TOKENS} MiniLM tokenizer tokens.",
        "- Default semantic recall: two relevant memory entries.",
        "- Customer facts recorded in the scripted session:",
        "",
        "```json",
        json.dumps(customer_facts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 3. Twelve-message scripted session",
        "",
        "This session used one agent and one memory instance across all "
        "12 customer messages. Each customer message received an agent response.",
        "",
        "| Turn | Customer message | Tools invoked |",
        "|---:|---|---|",
    ]

    for row in session_rows:
        message = row["customer_message"].replace("|", "\\|")
        tools = row["tools_used"] or "None"
        lines.append(f"| {row['turn']} | {message} | {tools} |")

    lines.extend([
        "",
        "The complete customer messages and agent responses are stored in "
        "`data/processed/agent_scripted_session.csv`. The full tool observations "
        "and trace entries are stored in "
        "`data/processed/agent_scripted_trace.json`.",
        "",
        "## 4. Eight-scenario evaluation",
        "",
        f"**Evaluation result: {passed_count}/{total_count} scenarios passed.**",
        "",
        "| ID | Scenario | Result |",
        "|---|---|---|",
    ])

    for row in evaluation_rows:
        lines.append(
            f"| {row['scenario_id']} | {row['scenario']} | {row['status']} |"
        )

    lines.extend([
        "",
        "Detailed scenario outputs are recorded in "
        "`data/processed/agent_evaluation.csv`.",
        "",
        "## 5. Evaluation observations",
        "",
        "- Policy answers are retrieved from the policy handbook and carry "
        "a policy citation.",
        "- Late-delivery compensation follows the 30-minute and 60-minute "
        "P01 thresholds.",
        "- Refund-risk predictions are presented as model estimates, not "
        "as refund approvals or rejections.",
        "- High-risk cases are identified for human review under P12.",
        "- Missing and unknown order IDs are handled separately.",
        "- Out-of-scope policy questions are refused when the RAG confidence "
        "threshold is not met.",
        "- Memory context is limited by the configured MiniLM tokenizer budget.",
        "",
        "## 6. Trace format",
        "",
        "Each trace record contains `thought`, `action`, `action_input`, "
        "and `observation`. The thought field is a concise operational "
        "rationale for the selected action, not hidden model reasoning.",
        "",
        "## 7. Limitations",
        "",
        "- The agent uses deterministic intent routing and a local mock LLM; "
        "it is not a production autonomous LLM agent.",
        "- Conversation memory is held in process and is not persisted across "
        "application restarts.",
        "- The eight scenarios are a small curated evaluation set and do not "
        "establish performance on all customer queries.",
        "- Synthetic order data and policy content are used for this project.",
        "- The refund-risk model provides a prediction and does not take "
        "financial or account actions.",
        "",
        "## 8. Generated artefacts",
        "",
        "- `src/tools.py`",
        "- `src/memory.py`",
        "- `src/agent.py`",
        "- `src/evaluate_agent.py`",
        "- `data/processed/agent_scripted_session.csv`",
        "- `data/processed/agent_scripted_trace.json`",
        "- `data/processed/agent_evaluation.csv`",
        "- `docs/agent_report.md`",
        "",
    ])

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    session_rows, full_trace, customer_facts = run_scripted_session()
    evaluation_rows = run_evaluations()

    write_report(
        session_rows,
        evaluation_rows,
        customer_facts,
    )

    passed = sum(row["passed"] for row in evaluation_rows)
    total = len(evaluation_rows)

    print("\n========== PART E SUMMARY ==========")
    print(f"Scripted customer messages: {len(session_rows)}")
    print(f"Evaluation scenarios passed: {passed}/{total}")
    print(f"Session CSV: {SESSION_CSV}")
    print(f"Trace JSON: {TRACE_JSON}")
    print(f"Evaluation CSV: {EVALUATION_CSV}")
    print(f"Report: {REPORT_PATH}")

    if passed != total:
        raise SystemExit(
            "One or more evaluation scenarios failed. "
            "Review the results before considering Part E complete."
        )

    print("\nPASS: All Part E evaluation scenarios passed.")


if __name__ == "__main__":
    main()
