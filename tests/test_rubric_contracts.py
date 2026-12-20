"""Rubric contract tests for reusable data, text, segmentation and agent interfaces."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.text_preprocessing import clean_ticket_text
from src.text import tfidf_manual, classify_ticket
from src.segments import build_customer_segments
from src.agent import SwiggyCareAgent, run_agent
from src.memory import ConversationMemory, Memory
from src.tools import search_policy

ROOT = Path(__file__).resolve().parents[1]


def test_clean_ticket_text_removes_all_forbidden_fragments_from_corpus():
    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    cleaned = tickets["ticket_text"].map(clean_ticket_text)
    forbidden = re.compile(r"\d|https?://|www\.|@[a-z0-9_]+|#[a-z0-9_]+|\bord\d+\b|[^a-z\s]")
    assert len(cleaned) == 900
    assert all(not forbidden.search(text) for text in cleaned)


def test_manual_tfidf_uses_unsmoothed_assignment_formula():
    corpus = [
        "refund refund delayed",
        "refund approved",
        "late order",
    ]
    expected = (2 / 3) * np.log(3 / 2)
    assert abs(tfidf_manual(corpus, 0, "refund") - expected) < 1e-12


def test_segmentation_builds_one_mapping_per_customer_and_onehot_orders():
    orders = pd.read_csv(ROOT / "data" / "processed" / "orders_features.csv")
    customers, mapping, profiles, metrics, model_table, scaler, model, best_k, columns = (
        build_customer_segments(orders)
    )
    assert len(customers) == 1048
    assert mapping["customer_id"].is_unique
    assert len(model_table) == 4000
    assert set(metrics["k"]) == {2, 3, 4, 5, 6}
    assert any(column.startswith("segment_") for column in model_table.columns)
    assert profiles["order_level_refund_rate"].between(0, 1).all()
    assert model is not None and scaler is not None


def test_agent_rejects_malformed_unknown_and_empty_without_extra_tools():
    agent = SwiggyCareAgent(memory=ConversationMemory())
    malformed = agent.process_message("Where is ORD00026?")
    assert malformed["tool_results"] == {}
    assert "six digits" in malformed["response"]

    unknown = agent.process_message("ORD999999 never reached me")
    assert list(unknown["tool_results"]) == ["get_order_details"]
    assert unknown["tool_results"]["get_order_details"]["status"] == "error"

    empty = agent.process_message("   ")
    assert empty["tool_results"] == {}
    assert "did not receive a message" in empty["response"]


def test_agent_memory_tracks_customer_turn_numbers():
    memory = ConversationMemory()
    memory.add_turn("user", "First question")
    memory.add_turn("AI", "First answer")
    memory.add_turn("user", "Second question")
    recalled = memory.recall("First question", k=5)
    user_turn = next(item for item in recalled if item["text"].lower().startswith("user: first"))
    assert user_turn["turn_number"] == 1
    assert memory.count_tokens("one two three") == 3


def test_required_ticket_example_routes_to_late_delivery():
    category, confidence = classify_ticket("my order has not arrived and it is late")
    assert category == "late_delivery"
    assert 0 <= confidence <= 1


def test_assignment_facing_memory_alias_and_run_agent_answer_key():
    assert Memory is ConversationMemory
    result = run_agent("How long does a card refund take?", Memory())
    assert result["answer"] == result["response"]
    assert isinstance(result["trace"], list)
    assert all(
        {"thought", "action", "action_input", "observation"} <= set(entry)
        for entry in result["trace"]
    )


def test_search_policy_tool_returns_three_ranked_chunks():
    result = search_policy("How long does a UPI refund take after approval?")
    assert result["status"] == "success"
    ranked = result["data"]["top_results"]
    assert len(ranked) == 3
    scores = [item["score"] for item in ranked]
    assert scores == sorted(scores, reverse=True)
    assert all({"chunk_id", "policy_id", "text", "score"} <= set(item) for item in ranked)
