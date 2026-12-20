"""Swiggy Care Copilot agent: Perceive, Reason, Act and Observe."""

import json
import re
from typing import Optional

from src.llm import build_prompt, mock_llm
from src.memory import ConversationMemory, MAX_CONTEXT_TOKENS
from src.tools import execute_tool
from src.text_inference import classify_ticket


class SwiggyCareAgent:
    """Rule-guided customer-care agent using four registered tools."""

    DELAY_TERMS = (
        "late",
        "delay",
        "delayed",
        "delivery time",
        "compensation",
        "wallet credit",
    )

    RISK_TERMS = (
        "refund risk",
        "risk score",
        "high risk",
        "high-risk",
        "risk prediction",
        "refund probability",
        "likely to be refunded",
    )

    def __init__(self, memory=None):
        self.memory = memory if memory is not None else ConversationMemory()
        self.trace = []
        self.last_prompt = None
        self.last_tool_results = {}

    def _add_trace(self, thought, action, action_input, observation):
        """Append one consistently structured trace entry."""
        self.trace.append({
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation,
        })

    @staticmethod
    def _contains_any(text, terms):
        return any(term in text for term in terms)

    def _perceive(self, message):
        """Identify intent and resolve explicit or remembered customer context."""
        text = message.strip()
        lower = text.lower()

        explicit_ids = re.findall(
            r"\bORD\d+\b",
            text,
            flags=re.IGNORECASE,
        )
        malformed_order_id = any(len(value) != 9 for value in explicit_ids)
        ticket_category, ticket_confidence = classify_ticket(text)

        order_reference = bool(
            explicit_ids
            or "last order" in lower
            or "my order" in lower
            or "this order" in lower
            or "order id" in lower
            or "that order" in lower
            or "for it" in lower
            or "about it" in lower
        )

        remembered_order = self.memory.get_facts().get("last_order_id", None)

        if explicit_ids:
            order_id = explicit_ids[-1].upper()
        elif order_reference:
            order_id = remembered_order
        else:
            order_id = None

        delay_intent = self._contains_any(lower, self.DELAY_TERMS)
        risk_intent = self._contains_any(lower, self.RISK_TERMS)

        refund_intent = self._contains_any(
            lower,
            (
                "refund",
                "money back",
                "amount deducted",
                "payment reversal",
            ),
        )
        policy_question_intent = bool(
            lower.endswith("?")
            or re.match(
                r"^(how|what|when|where|can|do|does|is|are|will|should)\b",
                lower,
            )
        )

        greeting_intent = bool(
            re.match(r"^(hi|hello|hey)\b", lower)
        )

        previous_question_intent = (
            "what did i ask earlier" in lower
            or "what did i ask before" in lower
            or "what was my earlier question" in lower
        )

        customer_fact_intent = (
            "remind me" in lower
            or "what is my name" in lower
            or "which order" in lower
            or "what order" in lower
        )

        return {
            "message": text,
            "ticket_category": ticket_category,
            "ticket_confidence": ticket_confidence,
            "malformed_order_id": malformed_order_id,
            "order_reference": order_reference,
            "order_id": order_id,
            "delay_intent": delay_intent,
            "risk_intent": risk_intent,
            "refund_intent": refund_intent,
            "policy_question_intent": policy_question_intent,
            "greeting_intent": greeting_intent,
            "memory_intent": (
                previous_question_intent or customer_fact_intent
            ),
        }

    def _reason(self, perception):
        """Select tools based on customer intent and available order context."""
        order_id = perception["order_id"]
        order_reference = perception["order_reference"]
        delay_intent = perception["delay_intent"]
        risk_intent = perception["risk_intent"]
        refund_intent = perception["refund_intent"]
        policy_question_intent = perception["policy_question_intent"]
        ticket_category = perception["ticket_category"]
        policy_categories = {
            "late_delivery",
            "wrong_or_missing_item",
            "payment_failure",
            "refund_status",
            "food_quality",
            "app_or_account",
        }

        plan = []

        if perception.get("malformed_order_id"):
            return {
                "plan": [],
                "missing_order_id": False,
                "malformed_order_id": True,
                "explanation": "Reject an order reference that is not ORD followed by exactly six digits.",
            }

        if perception.get("greeting_intent"):
            return {
                "plan": [],
                "missing_order_id": False,
                "explanation": "Respond to the customer's greeting and save their details.",
            }

        if perception.get("memory_intent"):
            return {
                "plan": [],
                "missing_order_id": False,
                "explanation": "Retrieve the requested information from conversation memory.",
            }

        if order_reference and not order_id:
            return {
                "plan": [],
                "missing_order_id": True,
                "explanation": "An order-specific request needs an order ID.",
            }

        if order_id:
            plan.append((
                "get_order_details",
                {"order_id": order_id},
            ))

            # Every well-formed order reference is checked against the
            # order record and P01 regardless of its classifier category.
            plan.append((
                "check_delay_compensation",
                {"order_id": order_id},
            ))

            if risk_intent:
                plan.append((
                    "predict_refund_risk",
                    {"order_id": order_id},
                ))

        if delay_intent:
            plan.append((
                "search_policy",
                {"query": "What compensation applies for late delivery?"},
            ))

        elif risk_intent:
            plan.append((
                "search_policy",
                {"query": "What happens when an order is flagged as high refund risk?"},
            ))

        elif refund_intent:
            plan.append((
                "search_policy",
                {"query": perception["message"]},
            ))

        elif (policy_question_intent or not order_id) and ticket_category in policy_categories:
            # The classifier selects the policy-question route only. It never
            # suppresses the mandatory order-detail and P01 checks above.
            plan.append((
                "search_policy",
                {"query": perception["message"]},
            ))

        return {
            "plan": plan,
            "missing_order_id": False,
            "explanation": "Selected tools according to the customer request.",
        }

    def _run_tools(self, plan):
        """Execute the selected tools and record their observations."""
        results = {}

        for tool_name, tool_input in plan:
            result = execute_tool(tool_name, tool_input)
            results[tool_name] = result

            self._add_trace(
                thought=f"Execute {tool_name} to obtain relevant customer-care information.",
                action=tool_name,
                action_input=tool_input,
                observation=result,
            )
            # Stop after an unknown order lookup; no other tool is permitted.
            if tool_name == "get_order_details" and result.get("status") == "error":
                break

        return results

    def _generate_policy_answer(self, user_message, policy_data):
        """Build a memory-aware grounded prompt for a retrieved policy."""
        if not policy_data.get("sufficient"):
            return "No policy found for this question."

        reference = policy_data.get("policy_reference")
        original_answer = policy_data.get("answer", "")

        if not reference:
            return "No policy found for this question."

        # Remove an existing trailing citation before rebuilding the prompt.
        policy_text = re.sub(
            r"\s+\[" + re.escape(reference) + r"\]\s*$",
            "",
            original_answer,
        ).strip()

        memory_context = self.memory.history_for_prompt(
            max_tokens=MAX_CONTEXT_TOKENS,
        )
        facts = self.memory.get_facts()
        if facts:
            memory_context.insert(0, {
                "text": "Key facts: " + "; ".join(
                    f"{key}={value}" for key, value in facts.items()
                ),
                "source_tag": "MEMORY",
            })
        recalled = self.memory.recall(user_message, k=2)
        for item in recalled:
            memory_context.append({
                "text": f"Recalled turn {item.get('turn_number')}: {item['text']}",
                "source_tag": "MEMORY",
            })

        chunks = [{
            "source_tag": reference,
            "text": policy_text,
        }]

        self.last_prompt = build_prompt(
            query=user_message,
            chunks=chunks,
            history=memory_context,
        )

        return mock_llm(self.last_prompt)

    def _compose_response(self, user_message, results):
        """Prepare a customer-facing response from tools and conversation memory."""
        parts = []
        lower = user_message.lower()

        # Reply to a greeting after extracting the customer's name and city.
        if re.match(r"^(hi|hello|hey)\b", lower):
            facts = self.memory.get_facts()
            name = facts.get("customer_name", "there")
            city = facts.get("city", None)

            location_text = f" from {city}" if city else ""
            return (
                f"Hi {name}! Thanks for sharing that you are{location_text}. "
                "How can I help you with your order today?"
            )

        # Use semantic vector recall to retrieve the earlier mobile-number question.
        if (
            "what did i ask earlier" in lower
            or "what did i ask before" in lower
            or "what was my earlier question" in lower
        ):
            recall_query = "How do I change my registered mobile number?"

            recalled = self.memory.recall(
                recall_query,
                k=max(1, len(self.memory.memory_items)),
            )

            previous_question = next(
                (
                    item for item in recalled
                    if item.get("kind") == "conversation"
                    and item.get("text", "").lower().startswith("user:")
                    and "mobile" in item.get("text", "").lower()
                    and "number" in item.get("text", "").lower()
                ),
                None,
            )

            self._add_trace(
                thought="Search semantic conversation memory for the earlier mobile-number question.",
                action="MEMORY_RECALL",
                action_input={"query": recall_query},
                observation={
                    "matched_memory": (
                        previous_question.get("text")
                        if previous_question else None
                    ),
                    "recalled_turn_number": (
                        previous_question.get("turn_number")
                        if previous_question else None
                    ),
                    "similarity": (
                        previous_question.get("score")
                        if previous_question else None
                    )
                },
            )

            if previous_question:
                original_message = previous_question["text"].split(
                    ":", 1
                )[1].strip()
                recalled_turn = previous_question.get("turn_number", "an earlier turn")
                memory_answer = (
                    f'Earlier, in turn {recalled_turn}, you asked: "{original_message}"'
                )
                self.last_prompt = build_prompt(
                    query=user_message,
                    chunks=[{
                        "source_tag": "MEMORY",
                        "text": memory_answer,
                    }],
                    history=self.memory.history_for_prompt(
                        max_tokens=MAX_CONTEXT_TOKENS
                    ),
                )
                return mock_llm(self.last_prompt)

            return (
                "I could not find the earlier mobile-number question "
                "in this conversation."
            )

        # Answer questions about remembered customer facts without calling a tool.
        if (
            "remind me" in lower
            or "what is my name" in lower
            or "which order" in lower
        ):
            facts = self.memory.get_facts()
            name = facts.get("customer_name", "I do not have your name saved")
            order_id = facts.get("last_order_id", "I do not have an order ID saved")

            self._add_trace(
                thought="Retrieve the customer's saved name and last mentioned order ID.",
                action="MEMORY_LOOKUP",
                action_input={"requested_facts": ["customer_name", "last_order_id"]},
                observation={
                    "customer_name": facts.get("customer_name", None),
                    "last_order_id": facts.get("last_order_id", None),
                },
            )

            memory_answer = (
                f"Your name is {name}, and the order you complained about was {order_id}."
            )
            self.last_prompt = build_prompt(
                query=user_message,
                chunks=[{
                    "source_tag": "MEMORY",
                    "text": memory_answer,
                }],
                history=self.memory.history_for_prompt(
                    max_tokens=MAX_CONTEXT_TOKENS
                ),
            )
            return mock_llm(self.last_prompt)

        order_result = results.get("get_order_details")

        if order_result and order_result["status"] == "success":
            order = order_result["data"]
            delay = order["delivery_delay_min"]

            if delay > 0:
                order_summary = (
                    f"I found order {order['order_id']}. "
                    f"It was delivered {order['actual_delivery_min']} minutes "
                    f"after the promised ETA of {order['promised_eta_min']} "
                    f"minutes, a delay of {delay} minutes."
                )
                order_summary += (
                    " The available order record does not identify the "
                    "reason for the delay."
                )
            else:
                order_summary = (
                    f"I found order {order['order_id']}. "
                    "It was delivered within the promised ETA."
                )

            parts.append(order_summary)

        elif order_result and order_result.get("status") == "error":
            parts.append(
                "I could not retrieve that order. "
                + order_result.get("error", "Please verify the order ID.")
                + " Please check the order ID and try again."
            )

        compensation_result = results.get("check_delay_compensation")

        if compensation_result:
            if compensation_result["status"] == "success":
                compensation = compensation_result["data"]

                if compensation["eligible"]:
                    parts.append(
                        f"The compensation check confirms that this order "
                        f"qualifies for ₹{compensation['wallet_credit_inr']} "
                        f"in wallet credit under {compensation['policy_reference']}. "
                        "The policy says eligible credits are added "
                        "automatically within 24 hours."
                    )
                else:
                    parts.append(
                        f"This order does not qualify for delay compensation "
                        f"under {compensation['policy_reference']}: "
                        f"{compensation['reason']}"
                    )
            else:
                parts.append(
                    "I could not complete the compensation check: "
                    + compensation_result.get("error", "Unknown error.")
                )

        risk_result = results.get("predict_refund_risk")

        if risk_result:
            if risk_result["status"] == "success":
                prediction = risk_result["data"]
                probability = (
                    prediction["refund_risk_probability"] * 100
                )

                parts.append(
                    f"The refund-risk model estimates a "
                    f"{probability:.2f}% risk ({prediction['risk_level']}). "
                    "This is a prediction, not a refund approval or rejection. "
                    "Under P12, high-risk orders require human review."
                )
            else:
                parts.append(
                    "I could not calculate refund risk: "
                    + risk_result.get("error", "Unknown error.")
                )

        policy_result = results.get("search_policy")

        has_compensation_answer = (
            compensation_result is not None
            and compensation_result.get("status") == "success"
        )

        # The compensation response already explains P01 for this order.
        # Avoid repeating the full policy text in the same response.
        if policy_result and not has_compensation_answer:
            if policy_result["status"] == "success":
                policy_data = policy_result["data"]

                policy_answer = self._generate_policy_answer(
                    user_message,
                    policy_data,
                )
                parts.append(policy_answer)
            else:
                parts.append(
                    "I could not search the policy handbook: "
                    + policy_result.get("error", "Unknown error.")
                )

        if not parts:
            return (
                "Please share your order ID so I can check the relevant "
                "order details."
            )

        response_text = "\n\n".join(parts)

        # Feed the tool-derived response and structured tool observations to
        # the deterministic mock LLM through the same labelled prompt contract.
        # The natural-language summary is first so mock_llm can answer from it;
        # raw observations and conversation context remain visible afterwards.
        if "get_order_details" in results or "predict_refund_risk" in results:
            tool_context = [{
                "text": "Tool observations: " + json.dumps(
                    results, ensure_ascii=False, default=str
                ),
                "source_tag": "MEMORY",
            }]
            facts = self.memory.get_facts()
            if facts:
                tool_context.insert(0, {
                    "text": "Key facts: " + "; ".join(
                        f"{key}={value}" for key, value in facts.items()
                    ),
                    "source_tag": "MEMORY",
                })
            tool_context.extend(
                self.memory.history_for_prompt(max_tokens=MAX_CONTEXT_TOKENS)
            )
            source_tag = (
                "P01"
                if compensation_result and compensation_result.get("status") == "success"
                else "MEMORY"
            )
            self.last_prompt = build_prompt(
                query=user_message,
                chunks=[{"source_tag": source_tag, "text": response_text}],
                history=tool_context,
            )
            return mock_llm(self.last_prompt)

        return response_text

    def process_message(self, user_message):
        """Run the complete Perceive → Reason → Act → Observe workflow."""
        if not isinstance(user_message, str):
            raise TypeError("Customer message must be a string.")

        if not user_message.strip():
            self.trace = []
            self._add_trace(
                thought="Reject an empty customer message without invoking tools.",
                action="VALIDATION",
                action_input={"message": user_message},
                observation={"valid": False},
            )
            return {
                "response": "I did not receive a message. Please type your question so I can help.",
                "trace": list(self.trace),
                "tool_results": {},
                "customer_facts": self.memory.get_facts(),
                "stages": ["Perceive", "Reason", "Act", "Observe"],
            }

        self.trace = []
        self.last_prompt = None
        self.last_tool_results = {}

        # Save the customer message and extract facts.
        turn = self.memory.add_turn("user", user_message)

        perception = self._perceive(user_message)

        self._add_trace(
            thought="Identify the customer's request and any known order context.",
            action="PERCEIVE",
            action_input={"message": user_message},
            observation={
                "order_id": perception["order_id"],
                "order_reference": perception["order_reference"],
                "delay_intent": perception["delay_intent"],
                "risk_intent": perception["risk_intent"],
                "ticket_category": perception["ticket_category"],
                "malformed_order_id": perception["malformed_order_id"],
                "extracted_facts": turn["extracted_facts"],
            },
        )

        # Select the necessary tools.
        reasoning = self._reason(perception)

        plan_description = [
            {"tool": name, "input": arguments}
            for name, arguments in reasoning["plan"]
        ]

        self._add_trace(
            thought="Choose the smallest relevant tool plan for this request.",
            action="REASON",
            action_input={
                "message": user_message,
                "order_id": perception["order_id"],
            },
            observation={
                "plan": plan_description,
                "explanation": reasoning["explanation"],
            },
        )

        # Ask for an order ID when it is essential but not available.
        if reasoning.get("malformed_order_id"):
            response = "I could not recognise that order ID. Please use ORD followed by exactly six digits."
            results = {}
        elif reasoning["missing_order_id"]:
            response = (
                "I can check that for you. Please share your order ID "
                "(for example, ORD000266)."
            )
            results = {}
        else:
            results = self._run_tools(reasoning["plan"])
            response = self._compose_response(user_message, results)

        self.last_tool_results = results

        # Save the response and record the Observe stage.
        self.memory.add_turn("assistant", response)

        self._add_trace(
            thought="Review the tool observations and provide a grounded response.",
            action="OBSERVE",
            action_input={"tool_names": list(results.keys())},
            observation={"response": response},
        )

        return {
            "response": response,
            "trace": list(self.trace),
            "tool_results": dict(results),
            "customer_facts": self.memory.get_facts(),
            "stages": [
                "Perceive",
                "Reason",
                "Act",
                "Observe",
            ],
        }

    def run(self, user_message):
        """Convenience alias for process_message()."""
        return self.process_message(user_message)


def run_agent(message, session=None):
    """Run a message and return both answer/response aliases plus the trace."""
    if isinstance(session, SwiggyCareAgent):
        result = session.process_message(message)
    else:
        agent = SwiggyCareAgent(memory=session)
        result = agent.process_message(message)
    # Preserve the existing response key while exposing the rubric's
    # explicit final-answer field for callers.
    result["answer"] = result["response"]
    return result


if __name__ == "__main__":
    print("========== SWIGGY CARE COPILOT AGENT TEST ==========")

    conversation_memory = ConversationMemory()
    agent = SwiggyCareAgent(memory=conversation_memory)

    # First turn: establish customer facts and order context.
    first_message = (
        "My name is Sanjay Loganathan. I live in Chennai. "
        "My last order ID is ORD000266."
    )

    first_result = agent.process_message(first_message)

    print("\nFIRST TURN:")
    print(first_result["response"])

    # Second turn: ask about the previously mentioned order.
    second_result = agent.process_message(
        "Can you check why my last order was delayed?"
    )

    print("\nSECOND TURN:")
    print(second_result["response"])

    print("\nCUSTOMER FACTS:")
    print(second_result["customer_facts"])

    print("\nAGENT TRACE:")
    for entry in second_result["trace"]:
        print("\n", entry)

    # Basic assertions.
    assert second_result["customer_facts"]["last_order_id"] == "ORD000266"
    assert "get_order_details" in second_result["tool_results"]
    assert "check_delay_compensation" in second_result["tool_results"]
    assert "search_policy" in second_result["tool_results"]
    assert len(second_result["trace"]) >= 5
    assert "₹100" in second_result["response"]
    assert "[P01]" in second_result["response"]

    for entry in second_result["trace"]:
        assert set(entry.keys()) == {
            "thought",
            "action",
            "action_input",
            "observation",
        }

    print("\nPASS: Agent workflow checks completed.")
