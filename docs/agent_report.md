# Part E - Swiggy Care Copilot Agent Report

## 1. Agent architecture

The agent uses a Perceive -> Reason -> Act -> Observe workflow.
It integrates four registered tools:

1. `get_order_details` - retrieves order information.
2. `check_delay_compensation` - checks P01 delay-credit eligibility.
3. `predict_refund_risk` - calls the trained refund-risk model.
4. `search_policy` - retrieves grounded policy answers using RAG.

The deterministic local mock LLM generates policy-grounded answers. The agent does not call an external LLM API.

## 2. Conversation memory

The memory module stores complete conversation turns, extracts customer facts and supports MiniLM semantic recall.

- Prompt memory limit: 150 MiniLM tokenizer tokens.
- Default semantic recall: two relevant memory entries.
- Customer facts recorded in the scripted session:

```json
{
  "customer_name": "Sanjay Loganathan",
  "city": "Chennai",
  "last_order_id": "ORD000266"
}
```

## 3. Twelve-message scripted session

This session used one agent and one memory instance across all 12 customer messages. Each customer message received an agent response.

| Turn | Customer message | Tools invoked |
|---:|---|---|
| 1 | My name is Sanjay Loganathan. I live in Chennai. My last order ID is ORD000266. | get_order_details |
| 2 | Can you show me the delivery details for my last order? | get_order_details |
| 3 | Was my last order late, and am I eligible for delay compensation? | get_order_details, check_delay_compensation, search_policy |
| 4 | Will the eligible wallet credit be added automatically? | search_policy |
| 5 | How long does a UPI refund take after approval? | search_policy |
| 6 | Can you check the refund risk for order ORD000266? | get_order_details, predict_refund_risk, search_policy |
| 7 | Why does a high-risk refund need human review? | search_policy |
| 8 | What happens if my care ticket remains unresolved for 48 hours? | search_policy |
| 9 | What is the reporting window for missing or wrong items? | search_policy |
| 10 | How quickly should I report cold or stale food? | search_policy |
| 11 | What benefits do Gold members get when contacting customer care? | search_policy |
| 12 | Please recap the delay compensation and refund risk findings for ORD000266. | get_order_details, check_delay_compensation, predict_refund_risk, search_policy |

The complete customer messages and agent responses are stored in `data/processed/agent_scripted_session.csv`. The full tool observations and trace entries are stored in `data/processed/agent_scripted_trace.json`.

## 4. Eight-scenario evaluation

**Evaluation result: 8/8 scenarios passed.**

| ID | Scenario | Result |
|---|---|---|
| S01 | UPI refund policy retrieval | PASS |
| S02 | Late-delivery compensation | PASS |
| S03 | Refund-risk prediction and human review | PASS |
| S04 | Missing order ID handling | PASS |
| S05 | Unknown order handling | PASS |
| S06 | Out-of-scope policy refusal | PASS |
| S07 | Customer fact extraction and memory | PASS |
| S08 | Agent trace and memory token limit | PASS |

Detailed scenario outputs are recorded in `data/processed/agent_evaluation.csv`.

## 5. Evaluation observations

- Policy answers are retrieved from the policy handbook and carry a policy citation.
- Late-delivery compensation follows the 30-minute and 60-minute P01 thresholds.
- Refund-risk predictions are presented as model estimates, not as refund approvals or rejections.
- High-risk cases are identified for human review under P12.
- Missing and unknown order IDs are handled separately.
- Out-of-scope policy questions are refused when the RAG confidence threshold is not met.
- Memory context is limited by the configured MiniLM tokenizer budget.

## 6. Trace format

Each trace record contains `thought`, `action`, `action_input`, and `observation`. The thought field is a concise operational rationale for the selected action, not hidden model reasoning.

## 7. Limitations

- The agent uses deterministic intent routing and a local mock LLM; it is not a production autonomous LLM agent.
- Conversation memory is held in process and is not persisted across application restarts.
- The eight scenarios are a small curated evaluation set and do not establish performance on all customer queries.
- Synthetic order data and policy content are used for this project.
- The refund-risk model provides a prediction and does not take financial or account actions.

## 8. Generated artefacts

- `src/tools.py`
- `src/memory.py`
- `src/agent.py`
- `src/evaluate_agent.py`
- `data/processed/agent_scripted_session.csv`
- `data/processed/agent_scripted_trace.json`
- `data/processed/agent_evaluation.csv`
- `docs/agent_report.md`
