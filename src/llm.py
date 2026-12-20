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
    """Return a deterministic answer based only on the first context chunk."""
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

    first_line = next(
        (
            line.strip()
            for line in context.splitlines()
            if line.strip()
        ),
        "",
    )

    match = re.match(
        r"^\[(P\d{2}|MEMORY)\]\s*(.*)$",
        first_line,
        flags=re.DOTALL,
    )

    if not match:
        return REFUSAL_MESSAGE

    source_tag = match.group(1)
    source_text = match.group(2).strip()

    if not source_text:
        return REFUSAL_MESSAGE

    # Do not synthesize unsupported claims. Use only the first context chunk.
    return f"{source_text} [{source_tag}]"
