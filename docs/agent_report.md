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
  "customer_name": "Aarav",
  "city": "Pune",
  "last_order_id": "ORD000266"
}
```

## 3. Twelve-message scripted session

This session used one agent and one memory instance across all 12 customer messages. Each customer message received an agent response.

| Turn | Customer message | Tools invoked |
|---:|---|---|
| 1 | Hi, I am Aarav from Pune. | None |
| 2 | My order ORD000266 was very late. | get_order_details, check_delay_compensation, search_policy |
| 3 | Will I get any compensation for it? | get_order_details, check_delay_compensation, search_policy |
| 4 | Also what is the refund timeline for UPI? | search_policy |
| 5 | Can I use two promo codes next time? | search_policy |
| 6 | How do I change my registered mobile number? | search_policy |
| 7 | Do Gold members get free delivery? | search_policy |
| 8 | The app freezes on the cart page. | search_policy |
| 9 | What is the cancellation fee after the restaurant accepts? | search_policy |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | search_policy |
| 11 | Remind me which order I complained about and what is my name? | None |
| 12 | What did I ask earlier about changing my number? | None |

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
