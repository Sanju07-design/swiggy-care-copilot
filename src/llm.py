"""Deterministic, local mock LLM and policy prompt builder."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"

REFUSAL_MESSAGE = "No policy found for this question."


def _format_context_chunk(chunk):
    source = (
        chunk.get("source_tag")
        or chunk.get("policy_id")
        or ""
    )

    if source == "INSUFFICIENT":
        return "[INSUFFICIENT]"

    if source == "MEMORY":
        return "[MEMORY] " + str(chunk.get("text", "")).strip()

    if not source and chunk.get("policy_ids"):
        source = chunk["policy_ids"][0]

    if not source:
        source = "UNKNOWN"

    if not str(source).startswith("["):
        source = f"[{source}]"

    return f"{source} {str(chunk.get('text', '')).strip()}"


def build_prompt(query, chunks, history):
    """Build a prompt with Goal, Context, Constraint, Format and Example."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    context_lines = []

    if chunks:
        for chunk in chunks:
            context_lines.append(_format_context_chunk(chunk))

    if history:
        for item in history:
            if isinstance(item, dict):
                text = item.get("text", "")
            else:
                text = str(item)

            if text.strip():
                context_lines.append(f"[MEMORY] {text.strip()}")

    if not context_lines:
        context_lines = ["[INSUFFICIENT]"]

    context = "\n".join(context_lines)

    static_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    return (
        static_prompt
        .replace("{{QUERY}}", query.strip())
        .replace("{{CONTEXT}}", context)
    )




def mock_llm(prompt):
    """Return a deterministic answer from the first context source only."""
    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string.")

    context_match = re.search(
        r"Context:\s*(.*?)\s*Constraint:",
        prompt,
        flags=re.DOTALL,
    )

    if not context_match:
        return REFUSAL_MESSAGE

    context = context_match.group(1).strip()

    if not context or "[INSUFFICIENT]" in context:
        return REFUSAL_MESSAGE

    source_match = re.match(
        r"^\[(P\d{2}|MEMORY)\]\s*",
        context,
    )

    if not source_match:
        return REFUSAL_MESSAGE

    source_tag = source_match.group(1)
    source_text = context[source_match.end():]

    # Stop before a second source, such as a MEMORY entry.
    next_source = re.search(
        r"(?m)^\[(?:P\d{2}|MEMORY)\]\s*",
        source_text,
    )

    if next_source:
        source_text = source_text[:next_source.start()]

    source_text = source_text.strip()
    lines = source_text.splitlines()

    # The heading is not needed in the customer-facing answer.
    if lines and lines[0].strip().startswith("## "):
        lines = lines[1:]

    answer_text = "\n".join(lines).strip()

    if not answer_text:
        return REFUSAL_MESSAGE

    # Keep the answer and citation below 80 words.
    words = answer_text.split()
    if len(words) > 78:
        answer_text = " ".join(words[:78])

    return f"{answer_text} [{source_tag}]"
