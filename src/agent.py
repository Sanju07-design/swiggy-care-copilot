"""Swiggy Care Copilot agent: Perceive, Reason, Act and Observe."""

import re
from typing import Optional

from src.llm import build_prompt, mock_llm
from src.memory import ConversationMemory, MAX_CONTEXT_TOKENS
from src.tools import execute_tool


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
        """Identify intent and resolve an explicitly or previously mentioned order."""
        text = message.strip()
        lower = text.lower()

        explicit_ids = re.findall(
            r"\bORD\d+\b",
            text,
            flags=re.IGNORECASE,
        )

        order_reference = bool(
            explicit_ids
            or "last order" in lower
            or "my order" in lower
            or "this order" in lower
            or "order id" in lower
        )

        remembered_order = self.memory.get_facts().get("last_order_id")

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

        return {
            "message": text,
            "order_reference": order_reference,
            "order_id": order_id,
            "delay_intent": delay_intent,
            "risk_intent": risk_intent,
            "refund_intent": refund_intent,
        }

    def _reason(self, perception):
        """Select tools based on customer intent and available order context."""
        order_id = perception["order_id"]
        order_reference = perception["order_reference"]
        delay_intent = perception["delay_intent"]
        risk_intent = perception["risk_intent"]
        refund_intent = perception["refund_intent"]

        plan = []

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

            if delay_intent:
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

        elif not order_id:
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
            query=user_message,
            k=2,
            max_tokens=MAX_CONTEXT_TOKENS,
        )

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
        """Prepare a customer-facing response from the tool observations."""
        parts = []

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

        return "\n\n".join(parts)

    def process_message(self, user_message):
        """Run the complete Perceive → Reason → Act → Observe workflow."""
        if not isinstance(user_message, str):
            raise TypeError("Customer message must be a string.")

        if not user_message.strip():
            raise ValueError("Customer message cannot be empty.")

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
        if reasoning["missing_order_id"]:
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


def run_agent(user_message, memory=None):
    """Run one message using a new agent or a supplied memory instance."""
    agent = SwiggyCareAgent(memory=memory)
    return agent.process_message(user_message)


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
