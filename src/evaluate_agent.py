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
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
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

        buffer_view = memory.history_for_prompt(max_tokens=MAX_CONTEXT_TOKENS)
        buffer_tokens = sum(memory.count_tokens(item["text"]) for item in buffer_view)
        recalled = [
            entry["observation"]
            for entry in result["trace"]
            if entry["action"] == "MEMORY_RECALL"
        ]
        session_rows.append({
            "turn": turn_number,
            "customer_message": message,
            "assistant_response": result["response"],
            "tools_used": ", ".join(tools_used),
            "buffer_tokens": buffer_tokens,
            "older_turns_dropped": len(buffer_view) < len(memory.get_history()),
            "recalled_turns": json.dumps(recalled, ensure_ascii=False),
        })

        full_trace.append({
            "turn": turn_number,
            "customer_message": message,
            "assistant_response": result["response"],
            "trace": result["trace"],
            "tool_results": result["tool_results"],
        })

    # Acceptance assertions for the scripted memory conversation.
    assert "104 minutes" in session_rows[2]["assistant_response"]
    assert "₹100" in session_rows[2]["assistant_response"]
    assert "Aarav" in session_rows[10]["assistant_response"]
    assert "ORD000266" in session_rows[10]["assistant_response"]
    assert "turn 6" in session_rows[11]["assistant_response"].lower()
    assert all(row["buffer_tokens"] <= MAX_CONTEXT_TOKENS for row in session_rows)
    assert session_rows[10]["older_turns_dropped"] is True
    assert session_rows[11]["older_turns_dropped"] is True
    turn_12_recall = json.loads(session_rows[11]["recalled_turns"])
    assert turn_12_recall and turn_12_recall[0]["recalled_turn_number"] == 6
    assert turn_12_recall[0]["similarity"] is not None

    with SESSION_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "turn",
                "customer_message",
                "assistant_response",
                "tools_used",
                "buffer_tokens",
                "older_turns_dropped",
                "recalled_turns",
            ],
        )
        writer.writeheader()
        writer.writerows(session_rows)

    TRACE_JSON.write_text(
        json.dumps(full_trace, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return session_rows, full_trace, memory.get_facts()


def scenario_order_case(order_id, expected_delay, expected_credit, message):
    agent = SwiggyCareAgent(memory=ConversationMemory())
    result = agent.process_message(message)
    details = result["tool_results"].get("get_order_details", {}).get("data", {})
    compensation = result["tool_results"].get("check_delay_compensation", {}).get("data", {})
    passed = (
        details.get("delivery_delay_min") == expected_delay
        and compensation.get("delay_min") == expected_delay
        and compensation.get("wallet_credit_inr") == expected_credit
        and compensation.get("policy_reference") == "P01"
        and "get_order_details" in result["tool_results"]
        and "check_delay_compensation" in result["tool_results"]
    )
    return passed, {
        "order_id": order_id,
        "expected_delay": expected_delay,
        "actual_delay": details.get("delivery_delay_min"),
        "expected_credit_inr": expected_credit,
        "actual_credit_inr": compensation.get("wallet_credit_inr"),
        "tools": list(result["tool_results"]),
        "response": result["response"],
    }


def scenario_01():
    return scenario_order_case("ORD000266", 104, 100, "ORD000266 was delivered so late, what do I get?")


def scenario_02():
    return scenario_order_case("ORD000047", 58, 50, "Order ORD000047 arrived late")


def scenario_03():
    return scenario_order_case("ORD000009", 30, 50, "ORD000009 reached after a long wait")


def scenario_04():
    return scenario_order_case("ORD000001", 29, 0, "ORD000001 was a bit late")


def scenario_05():
    return scenario_order_case("ORD000002", 8, 0, "ORD000002 was fine, just checking the status")


def scenario_unknown_order():
    agent = SwiggyCareAgent(memory=ConversationMemory())
    result = agent.process_message("ORD999999 never reached me")
    tools = list(result["tool_results"])
    details = result["tool_results"].get("get_order_details", {})
    passed = (
        tools == ["get_order_details"]
        and details.get("status") == "error"
        and "could not retrieve that order" in result["response"].lower()
    )
    return passed, {"tools": tools, "tool_result": details, "response": result["response"]}


def scenario_malformed_and_empty():
    malformed = SwiggyCareAgent(memory=ConversationMemory()).process_message("Where is ORD00026?")
    empty = SwiggyCareAgent(memory=ConversationMemory()).process_message("   ")
    passed = (
        not malformed["tool_results"]
        and "six digits" in malformed["response"]
        and not empty["tool_results"]
        and "did not receive a message" in empty["response"]
    )
    return passed, {
        "malformed_tools": list(malformed["tool_results"]),
        "malformed_response": malformed["response"],
        "empty_tools": list(empty["tool_results"]),
        "empty_response": empty["response"],
    }


def scenario_card_refund():
    agent = SwiggyCareAgent(memory=ConversationMemory())
    result = agent.process_message("How long does a card refund take?")
    passed = "5 to 7 business days" in result["response"] and result["response"].endswith("[P02]")
    return passed, {"tools": list(result["tool_results"]), "response": result["response"]}


SCENARIOS = [
    ("S01", "ORD000266 delay 104 minutes / INR 100", scenario_01),
    ("S02", "ORD000047 delay 58 minutes / INR 50", scenario_02),
    ("S03", "ORD000009 delay 30 minutes / INR 50", scenario_03),
    ("S04", "ORD000001 delay 29 minutes / INR 0", scenario_04),
    ("S05", "ORD000002 delay 8 minutes / INR 0", scenario_05),
    ("S06", "Unknown order calls only order lookup", scenario_unknown_order),
    ("S07", "Malformed order and empty message validation", scenario_malformed_and_empty),
    ("S08", "Card refund timeline cites P02", scenario_card_refund),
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
        "4. `search_policy` - returns the top-three ranked policy chunks and a grounded RAG answer.",
        "",
        "The deterministic local mock LLM generates policy-grounded answers. "
        "The agent does not call an external LLM API.",
        "",
        "## 2. Conversation memory",
        "",
        "The memory module stores complete conversation turns, extracts "
        "customer facts and supports MiniLM semantic recall.",
        "",
        f"- Prompt memory limit: {MAX_CONTEXT_TOKENS} whitespace-separated words.",
        "- The conversation buffer retains the most recent turns within the word budget; older turns remain in vector memory and key facts.",
        "- Semantic recall returns the two most similar past turns by cosine similarity.",
        "- Turn 3 uses the remembered order ID from key facts; turn 11 answers from the key-facts dictionary after older buffer turns are dropped; turn 12 uses vector recall of turn 6 and records its cosine similarity.",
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
        "| Turn | Customer message | Assistant answer | Tools invoked | Buffer tokens | Older turns dropped | Recalled turns / similarity |",
        "|---:|---|---|---|---:|---|---|",
    ]

    for row in session_rows:
        message = row["customer_message"].replace("|", "\\|")
        answer = row["assistant_response"].replace("|", "\\|").replace("\\n", " ")
        tools = row["tools_used"] or "None"
        recalled = row["recalled_turns"].replace("|", "\\|")
        lines.append(
            f"| {row['turn']} | {message} | {answer} | {tools} | "
            f"{row['buffer_tokens']} | {row['older_turns_dropped']} | {recalled} |"
        )

    lines.extend([
        "",
        "The complete customer messages and agent responses are stored in "
        "`data/processed/agent_scripted_session.csv`. The full tool observations "
        "and trace entries are stored in "
        "`data/processed/agent_scripted_trace.json`.",
        "",
        "## 4. Agent tool-selection rules",
        "",
        "| Condition | Tool behaviour |",
        "|---|---|",
        "| Malformed order ID or blank message | Polite validation response; no tool call |",
        "| Any well-formed order ID | get_order_details and check_delay_compensation |",
        "| Valid order ID plus refund-risk request | Also call predict_refund_risk |",
        "| Policy question (with or without an order ID) | search_policy in addition to mandatory order tools |",
        "| Unknown order ID | Call get_order_details once, then stop and refuse politely |",
        "| Name/order memory question | Read key facts; no order tools |",
        "| Earlier-question memory request | Use vector recall and cite the recalled turn number in the trace |",
        "",
        "## 5. Single-agent design",
        "",
        "A single agent is appropriate because the workflow has one shared customer context, four small tools and a deterministic rule table. It avoids hand-off latency and duplicated memory across specialist agents. The Perceive and Reason stages select the smallest relevant tool set, while the Observe stage combines tool results. Multiple agents would be justified if ticket volume, policy ownership or tool permissions became independently complex. A future split could use a triage agent for category and queue, an order agent for order and risk tools, and a policy agent for retrieval. The hand-off would carry the session ID, customer facts, order ID, ticket category and a structured tool-result summary. A coordinator would preserve one conversation memory and resolve conflicting specialist outputs.",
        "",
        "## 6. Eight-scenario evaluation",
        "",
        f"**Evaluation result: {passed_count}/{total_count} scenarios passed.**",
        "",
        "| ID | Scenario | Tools called | Compensation (INR) | Expected result matched |",
        "|---|---|---|---:|---|",
    ])

    for row in evaluation_rows:
        details = json.loads(row["details"]) if row["details"] else {}
        tools = details.get("tools")
        if tools is None:
            tools = (
                "Malformed: " + str(details.get("malformed_tools", []))
                + "; empty: " + str(details.get("empty_tools", []))
            )
        tools_text = ", ".join(tools) if isinstance(tools, list) else str(tools)
        credit = details.get("actual_credit_inr", "—")
        lines.append(
            f"| {row['scenario_id']} | {row['scenario']} | {tools_text} | "
            f"{credit} | {row['status']} |"
        )

    scenario_details = {
        row["scenario_id"]: json.loads(row["details"])
        for row in evaluation_rows
    }
    unknown_details = scenario_details.get("S06", {})
    validation_details = scenario_details.get("S07", {})

    lines.extend([
        "",
        "Detailed scenario outputs are recorded in "
        "`data/processed/agent_evaluation.csv`.",
        "",
        "## 7. Evaluation observations",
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
        "- The conversation buffer is limited to 150 whitespace-separated words; vector memory and key facts are retained.",
        "",
        "### Validation examples",
        "",
        "| Input | Tools called | Customer-facing response | Result |",
        "|---|---|---|---|",
        f"| ORD999999 never reached me | {', '.join(unknown_details.get('tools', [])) or 'None'} | {unknown_details.get('response', 'Not captured')} | {'PASS' if unknown_details.get('tool_result', {}).get('status') == 'error' else 'CHECK'} |",
        f"| Where is ORD00026? | {', '.join(validation_details.get('malformed_tools', [])) or 'None'} | {validation_details.get('malformed_response', 'Not captured')} | {'PASS' if not validation_details.get('malformed_tools') else 'CHECK'} |",
        f"| Whitespace-only message | {', '.join(validation_details.get('empty_tools', [])) or 'None'} | {validation_details.get('empty_response', 'Not captured')} | {'PASS' if not validation_details.get('empty_tools') else 'CHECK'} |",
        "",
        "The unknown but well-formed ID performs exactly one order lookup and stops after the not-found result. Malformed IDs and blank messages are refused before any tool executes.",
        "",
        "## 8. Trace format",
        "",
        "Each trace record contains `thought`, `action`, `action_input`, "
        "and `observation`. The thought field is a concise operational "
        "rationale for the selected action, not hidden model reasoning.",
        "",
        "## 9. Limitations",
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
        "## 10. Generated artefacts",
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
