"""Conversation history, customer facts and MiniLM vector memory."""

import re
from functools import lru_cache
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_CONTEXT_TOKENS = 150


@lru_cache(maxsize=1)
def load_embedding_model():
    """Load the same MiniLM model used by the text and RAG components."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


def _extract_customer_facts(text):
    """Extract the customer's name, city and most recent order ID."""
    facts = {}

    # Example: "My name is Sanjay Loganathan."
    name_patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z .'-]{0,50})",
        r"\byou can call me\s+([A-Za-z][A-Za-z .'-]{0,50})",
        r"\bcall me\s+([A-Za-z][A-Za-z .'-]{0,50})",
        r"\bI am\s+([A-Za-z][A-Za-z .'-]{0,50}?)(?=\s+from\b|[.!?,;]|$)",
        r"\bI'm\s+([A-Za-z][A-Za-z .'-]{0,50}?)(?=\s+from\b|[.!?,;]|$)",
    ]

    for pattern in name_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            name = match.group(1).strip()
            name = re.split(
                r"\b(?:and|but|because|i|my)\b",
                name,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .,!?;:")
            if name:
                facts["customer_name"] = name
                break

    # Example: "I live in Chennai."
    city_patterns = [
        r"\bI am\s+[A-Za-z][A-Za-z .'-]{0,30}?\s+from\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$)",
        r"\bmy city is\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bi live in\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bi am based in\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bi'm based in\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bi am from\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bi'm from\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
        r"\bcurrently in\s+([A-Za-z][A-Za-z .'-]{0,40}?)(?=[.!?,;]|$|\s+\b(?:and|but|my|i)\b)",
    ]

    for pattern in city_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            city = match.group(1).strip()
            city = re.split(
                r"\b(?:and|but|because|where|with)\b",
                city,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .,!?;:")
            if city:
                facts["city"] = city
                break

    # Capture the last order ID mentioned in the message.
    order_ids = re.findall(
        r"\bORD\d+\b",
        text,
        flags=re.IGNORECASE,
    )
    if order_ids:
        facts["last_order_id"] = order_ids[-1].upper()

    return facts


class ConversationMemory:
    """Maintain conversation turns, customer facts and vector memories."""

    def __init__(self, embedding_model=None):
        self.conversation_history = []
        self.user_turn_count = 0
        self.customer_facts = {}
        self.memory_items = []
        self.memory_embeddings = []
        self.embedding_model = embedding_model

    def _get_model(self):
        if self.embedding_model is None:
            self.embedding_model = load_embedding_model()
        return self.embedding_model

    def _embed(self, text):
        """Create a normalized MiniLM embedding."""
        vector = self._get_model().encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vector, dtype=np.float32)

    def _store_memory(self, text, kind="conversation", fact_key=None):
        """Store a text memory and its vector representation."""
        if fact_key is not None:
            # Keep only the newest value for each customer fact.
            keep_indices = [
                index
                for index, item in enumerate(self.memory_items)
                if item.get("fact_key") != fact_key
            ]
            self.memory_items = [
                self.memory_items[index] for index in keep_indices
            ]
            self.memory_embeddings = [
                self.memory_embeddings[index] for index in keep_indices
            ]

        vector = self._embed(text)

        self.memory_items.append({
            "text": text,
            "kind": kind,
            "fact_key": fact_key,
            "turn_number": self.user_turn_count,
        })
        self.memory_embeddings.append(vector)

    def add_turn(self, role, text):
        """Save a complete user or assistant turn."""
        if not isinstance(role, str) or not role.strip():
            raise ValueError("Role must be a non-empty string.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Turn text must be a non-empty string.")

        normalized_role = role.strip().lower()

        if normalized_role in ("assistant", "bot", "ai"):
            normalized_role = "AI"

        if normalized_role not in ("user", "AI"):
            raise ValueError("Role must be 'user' or 'AI'.")

        clean_text = text.strip()
        if normalized_role == "user":
            self.user_turn_count += 1

        # Keep every turn in chronological order.
        self.conversation_history.append({
            "role": normalized_role,
            "text": clean_text,
        })

        # Store each turn for semantic recall.
        self._store_memory(
            text=f"{normalized_role.title()}: {clean_text}",
            kind="conversation",
        )

        # Extract and update facts only from customer messages.
        if normalized_role == "user":
            extracted = _extract_customer_facts(clean_text)

            for key, value in extracted.items():
                self.customer_facts[key] = value
                self._store_memory(
                    text=f"{key.replace('_', ' ').title()}: {value}",
                    kind="customer_fact",
                    fact_key=key,
                )

        return {
            "role": normalized_role,
            "text": clean_text,
            "extracted_facts": (
                extracted if normalized_role == "user" else {}
            ),
        }

    def remember_fact(self, key, value):
        """Manually save a customer fact."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Fact key must be a non-empty string.")

        if value is None or not str(value).strip():
            raise ValueError("Fact value must not be empty.")

        key = key.strip()
        value = str(value).strip()

        self.customer_facts[key] = value

        self._store_memory(
            text=f"{key.replace('_', ' ').title()}: {value}",
            kind="customer_fact",
            fact_key=key,
        )

    def get_facts(self):
        """Return the currently remembered customer facts."""
        return dict(self.customer_facts)

    def get_history(self):
        """Return a copy of the full conversation history."""
        return [dict(item) for item in self.conversation_history]

    def recall(self, query, k=2):
        """Return the k most semantically relevant memory records."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Recall query cannot be empty.")

        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")

        if not self.memory_items:
            return []

        query_vector = self._embed(query.strip())
        matrix = np.vstack(self.memory_embeddings)

        # Embeddings are normalized, so dot product equals cosine similarity.
        scores = matrix @ query_vector

        ranked_indices = np.argsort(scores)[::-1][:k]

        results = []
        for index in ranked_indices:
            item = dict(self.memory_items[int(index)])
            item["score"] = float(scores[int(index)])
            results.append(item)

        return results

    def count_tokens(self, text):
        """Count assignment-defined tokens as whitespace-separated words."""
        return len(str(text).split())

    def history_for_prompt(
        self,
        query=None,
        k=2,
        max_tokens=MAX_CONTEXT_TOKENS,
    ):
        """
        Return the most recent conversation turns that fit the word budget.
        Semantic vector recall is a separate operation via recall(query, k).
        """
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")

        # Buffer view: most recent full conversation turns first.
        # Semantic recall remains available independently through recall(query, k).
        candidates = [
            {
                "text": f"{turn['role']}: {turn['text']}",
                "kind": "conversation",
            }
            for turn in reversed(self.conversation_history)
        ]

        selected = []
        used_tokens = 0

        for item in candidates:
            text = str(item["text"]).strip()
            token_count = self.count_tokens(text)

            if used_tokens + token_count > max_tokens:
                # The candidates are newest-first; older turns are dropped
                # once the next one no longer fits, preserving a true recency window.
                break

            selected.append({
                "text": text,
                "source_tag": "MEMORY",
                "kind": item.get("kind", "conversation"),
                "score": item.get("score"),
            })
            used_tokens += token_count

        return selected

    def clear(self):
        """Clear all conversation turns, facts and vector memories."""
        self.conversation_history.clear()
        self.user_turn_count = 0
        self.customer_facts.clear()
        self.memory_items.clear()
        self.memory_embeddings.clear()

    def __len__(self):
        return len(self.conversation_history)


# Module-level memory instance for simple use by the agent.
DEFAULT_MEMORY = ConversationMemory()

# Assignment-facing class name; retain the descriptive compatibility name too.\nMemory = ConversationMemory\n\n# Convenient module-level functions.
def add_turn(role, text):
    return DEFAULT_MEMORY.add_turn(role, text)


def recall(query, k=2):
    return DEFAULT_MEMORY.recall(query, k=k)


def history_for_prompt(
    query=None,
    k=2,
    max_tokens=MAX_CONTEXT_TOKENS,
):
    return DEFAULT_MEMORY.history_for_prompt(
        query=query,
        k=k,
        max_tokens=max_tokens,
    )


def get_customer_facts():
    return DEFAULT_MEMORY.get_facts()


def clear_memory():
    DEFAULT_MEMORY.clear()


if __name__ == "__main__":
    print("========== CONVERSATION MEMORY TEST ==========")

    memory = ConversationMemory()

    memory.add_turn(
        "user",
        "My name is Sanjay Loganathan. I live in Chennai. "
        "My last order ID is ORD000266.",
    )
    memory.add_turn(
        "assistant",
        "Hello Sanjay. How can I help with your order?",
    )
    memory.add_turn(
        "user",
        "Can you check why my last order was delayed?",
    )

    print("\nCUSTOMER FACTS:")
    print(memory.get_facts())

    print("\nFULL CONVERSATION HISTORY:")
    for turn in memory.get_history():
        print(turn)

    print("\nSEMANTIC RECALL:")
    recalled = memory.recall(
        "Which order did the customer ask about?",
        k=2,
    )
    for item in recalled:
        print(item)

    print("\nMEMORY CONTEXT FOR PROMPT:")
    prompt_context = memory.history_for_prompt(
        query="Which order did the customer ask about?",
        k=2,
        max_tokens=MAX_CONTEXT_TOKENS,
    )

    total_tokens = sum(
        memory.count_tokens(item["text"])
        for item in prompt_context
    )

    for item in prompt_context:
        print(item)

    print(
        "\nPrompt memory tokens:",
        total_tokens,
        "/",
        MAX_CONTEXT_TOKENS,
    )

    assert memory.get_facts()["customer_name"] == "Sanjay Loganathan"
    assert memory.get_facts()["city"] == "Chennai"
    assert memory.get_facts()["last_order_id"] == "ORD000266"
    assert len(memory) == 3
    assert len(recalled) <= 2
    assert total_tokens <= MAX_CONTEXT_TOKENS

    print("\nPASS: Conversation memory checks completed.")


# Assignment-facing class name; retain ConversationMemory for the API's
# existing import compatibility.
Memory = ConversationMemory
