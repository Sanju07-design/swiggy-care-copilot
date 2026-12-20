# Part E - Swiggy Care Copilot Agent Report

## 1. Agent architecture

The agent uses a Perceive -> Reason -> Act -> Observe workflow.
It integrates four registered tools:

1. `get_order_details` - retrieves order information.
2. `check_delay_compensation` - checks P01 delay-credit eligibility.
3. `predict_refund_risk` - calls the trained refund-risk model.
4. `search_policy` - returns the top-three ranked policy chunks and a grounded RAG answer.

The deterministic local mock LLM generates policy-grounded answers. The agent does not call an external LLM API.

## 2. Conversation memory

The memory module stores complete conversation turns, extracts customer facts and supports MiniLM semantic recall.

- Prompt memory limit: 150 whitespace-separated words.
- The conversation buffer retains the most recent turns within the word budget; older turns remain in vector memory and key facts.
- Semantic recall returns the two most similar past turns by cosine similarity.
- Turn 3 uses the remembered order ID from key facts; turn 11 answers from the key-facts dictionary after older buffer turns are dropped; turn 12 uses vector recall of turn 6 and records its cosine similarity.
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

| Turn | Customer message | Assistant answer | Tools invoked | Buffer tokens | Older turns dropped | Recalled turns / similarity |
|---:|---|---|---|---:|---|---|
| 1 | Hi, I am Aarav from Pune. | Hi Aarav! Thanks for sharing that you are from Pune. How can I help you with your order today? | None | 27 | False | [] |
| 2 | My order ORD000266 was very late. | I found order ORD000266. It was delivered 134 minutes after the promised ETA of 30 minutes, a delay of 104 minutes. The available order record does not identify the reason for the delay.

The compensation check confirms that this order qualifies for ₹100 in wallet credit under P01. The policy says eligible credits are added automatically within 24 hours. [P01] | get_order_details, check_delay_compensation, search_policy | 95 | False | [] |
| 3 | Will I get any compensation for it? | I found order ORD000266. It was delivered 134 minutes after the promised ETA of 30 minutes, a delay of 104 minutes. The available order record does not identify the reason for the delay.

The compensation check confirms that this order qualifies for ₹100 in wallet credit under P01. The policy says eligible credits are added automatically within 24 hours. [P01] | get_order_details, check_delay_compensation, search_policy | 137 | True | [] |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] [P02] | search_policy | 125 | True | [] |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] [P08] | search_policy | 94 | True | [] |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] [P09] | search_policy | 139 | True | [] |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] [P11] | search_policy | 124 | True | [] |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] [P10] | search_policy | 130 | True | [] |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] [P07] | search_policy | 140 | True | [] |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] [P06] | search_policy | 143 | True | [] |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav, and the order you complained about was ORD000266. [MEMORY] | None | 126 | True | [] |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" [MEMORY] | None | 142 | True | [{"matched_memory": "User: How do I change my registered mobile number?", "recalled_turn_number": 6, "similarity": 0.946118175983429}] |

The complete customer messages and agent responses are stored in `data/processed/agent_scripted_session.csv`. The full tool observations and trace entries are stored in `data/processed/agent_scripted_trace.json`.

## 4. Agent tool-selection rules

| Condition | Tool behaviour |
|---|---|
| Malformed order ID or blank message | Polite validation response; no tool call |
| Any well-formed order ID | get_order_details and check_delay_compensation |
| Valid order ID plus refund-risk request | Also call predict_refund_risk |
| Policy question (with or without an order ID) | search_policy in addition to mandatory order tools |
| Unknown order ID | Call get_order_details once, then stop and refuse politely |
| Name/order memory question | Read key facts; no order tools |
| Earlier-question memory request | Use vector recall and cite the recalled turn number in the trace |

## 5. Single-agent design

A single agent is appropriate because the workflow has one shared customer context, four small tools and a deterministic rule table. It avoids hand-off latency and duplicated memory across specialist agents. The Perceive and Reason stages select the smallest relevant tool set, while the Observe stage combines tool results. Multiple agents would be justified if ticket volume, policy ownership or tool permissions became independently complex. A future split could use a triage agent for category and queue, an order agent for order and risk tools, and a policy agent for retrieval. The hand-off would carry the session ID, customer facts, order ID, ticket category and a structured tool-result summary. A coordinator would preserve one conversation memory and resolve conflicting specialist outputs.

## 6. Eight-scenario evaluation

**Evaluation result: 8/8 scenarios passed.**

| ID | Scenario | Tools called | Compensation (INR) | Expected result matched |
|---|---|---|---:|---|
| S01 | ORD000266 delay 104 minutes / INR 100 | get_order_details, check_delay_compensation, search_policy | 100 | PASS |
| S02 | ORD000047 delay 58 minutes / INR 50 | get_order_details, check_delay_compensation, search_policy | 50 | PASS |
| S03 | ORD000009 delay 30 minutes / INR 50 | get_order_details, check_delay_compensation | 50 | PASS |
| S04 | ORD000001 delay 29 minutes / INR 0 | get_order_details, check_delay_compensation, search_policy | 0 | PASS |
| S05 | ORD000002 delay 8 minutes / INR 0 | get_order_details, check_delay_compensation | 0 | PASS |
| S06 | Unknown order calls only order lookup | get_order_details | — | PASS |
| S07 | Malformed order and empty message validation | Malformed: []; empty: [] | — | PASS |
| S08 | Card refund timeline cites P02 | search_policy | — | PASS |

Detailed scenario outputs are recorded in `data/processed/agent_evaluation.csv`.

## 7. Evaluation observations

- Policy answers are retrieved from the policy handbook and carry a policy citation.
- Late-delivery compensation follows the 30-minute and 60-minute P01 thresholds.
- Refund-risk predictions are presented as model estimates, not as refund approvals or rejections.
- High-risk cases are identified for human review under P12.
- Missing and unknown order IDs are handled separately.
- Out-of-scope policy questions are refused when the RAG confidence threshold is not met.
- The conversation buffer is limited to 150 whitespace-separated words; vector memory and key facts are retained.

### Validation examples

| Input | Tools called | Customer-facing response | Result |
|---|---|---|---|
| ORD999999 never reached me | get_order_details | I could not retrieve that order. 'Order ORD999999 was not found.' Please check the order ID and try again. [MEMORY] | PASS |
| Where is ORD00026? | None | I could not recognise that order ID. Please use ORD followed by exactly six digits. | PASS |
| Whitespace-only message | None | I did not receive a message. Please type your question so I can help. | PASS |

The unknown but well-formed ID performs exactly one order lookup and stops after the not-found result. Malformed IDs and blank messages are refused before any tool executes.

## 8. Trace format

Each trace record contains `thought`, `action`, `action_input`, and `observation`. The thought field is a concise operational rationale for the selected action, not hidden model reasoning.

## 9. Limitations

- The agent uses deterministic intent routing and a local mock LLM; it is not a production autonomous LLM agent.
- Conversation memory is held in process and is not persisted across application restarts.
- The eight scenarios are a small curated evaluation set and do not establish performance on all customer queries.
- Synthetic order data and policy content are used for this project.
- The refund-risk model provides a prediction and does not take financial or account actions.

## 10. Generated artefacts

- `src/tools.py`
- `src/memory.py`
- `src/agent.py`
- `src/evaluate_agent.py`
- `data/processed/agent_scripted_session.csv`
- `data/processed/agent_scripted_trace.json`
- `data/processed/agent_evaluation.csv`
- `docs/agent_report.md`
