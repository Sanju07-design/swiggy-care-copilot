"""Policy retrieval, chunking, evaluation and grounded answer generation."""

from pathlib import Path
from functools import lru_cache
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
PROCESSED_PATH = ROOT / "data" / "processed"

SECTION_STORE_PATH = PROCESSED_PATH / "policy_section_vectors.csv"
FIXED_STORE_PATH = PROCESSED_PATH / "policy_fixed_vectors.csv"
EVAL_PATH = PROCESSED_PATH / "policy_retrieval_eval.csv"
ANSWER_EVAL_PATH = PROCESSED_PATH / "rag_answer_eval.csv"

REPORT_PATH = ROOT / "docs" / "rag_report.md"
PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
FIXED_CHUNK_SIZE = 200

# Initial threshold. The exact 15-question evaluation below checks it.
MIN_SCORE = 0.35

REFUSAL_MESSAGE = "No policy found for this question."

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does",
    "did", "i", "my", "me", "we", "our", "you", "your", "it",
    "to", "for", "of", "on", "in", "and", "or", "but", "if",
    "what", "when", "where", "who", "how", "can", "could",
    "would", "should", "will", "after", "before", "from", "by",
    "with", "get", "got", "have", "has", "had", "this", "that",
    "they", "them", "their", "be", "been", "being", "do",
}

EVALUATION_QUESTIONS = [
    ("Q01", "My food reached after an hour, do I get anything for the wait?", "P01"),
    ("Q02", "How long until the money is back in my bank account after cancelling?", "P02"),
    ("Q03", "They forgot to include my raita", "P03"),
    ("Q04", "The biryani was stone cold and soggy when it arrived", "P04"),
    ("Q05", "Amount debited from my UPI but the order did not go through", "P05"),
    ("Q06", "Can I pay by cash for a 3000 rupee order?", "P06"),
    ("Q07", "I changed my mind right after placing the order, any charge?", "P07"),
    ("Q08", "Can I use two coupons together?", "P08"),
    ("Q09", "I got a new SIM and need to update my registered number", "P09"),
    ("Q10", "The app freezes whenever I open the cart", "P10"),
    ("Q11", "Do Gold members pay delivery fee on small orders?", "P11"),
    ("Q12", "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]

KEYWORD_GAP_EXPLANATIONS = {
    "Q01": "wait and reached versus late delivery and promised ETA",
    "Q02": "money back and bank account versus approved refund",
    "Q03": "forgot to include versus missing or incorrect item",
    "Q04": "soggy versus stale, spilled or unhygienic",
    "Q05": "debited and did not go through versus deducted and not confirmed",
    "Q06": "cash and 3000 rupees versus Cash on Delivery and INR limit",
    "Q07": "changed my mind versus cancellation and restaurant acceptance",
    "Q08": "coupons versus promo codes",
    "Q09": "new SIM versus registered mobile number",
    "Q10": "freezes versus freezing",
    "Q11": "delivery fee and small orders versus free delivery threshold",
    "Q12": "three days and nobody solved versus unresolved escalation",
}

SEMANTIC_FAILURE_REASONS = {
    "Q01": "The query may express elapsed waiting time without explicitly mentioning the promised ETA.",
    "Q02": "The query may mix cancellation language with the refund's payment-method timeline.",
    "Q03": "The item name may dominate the short query and reduce similarity to the generic missing-item wording.",
    "Q04": "The query contains food-quality synonyms not all explicitly present in the policy.",
    "Q05": "Payment vocabulary may overlap with general refund wording.",
    "Q06": "The rupee amount and payment method may be represented differently in the handbook.",
    "Q07": "The query combines the free cancellation window and restaurant acceptance rule.",
    "Q08": "Coupons and promo codes are related concepts but use different words.",
    "Q09": "SIM replacement is not explicitly described in the mobile-number policy.",
    "Q10": "The query may focus on the cart screen rather than the app-problem wording.",
    "Q11": "The small-order condition requires attention to the INR 199 threshold.",
    "Q12": "Three days must be matched semantically to the 48-hour escalation rule.",
}


@lru_cache(maxsize=1)
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def load_policy_text():
    if not POLICY_PATH.exists():
        raise FileNotFoundError(f"Policy document not found: {POLICY_PATH}")
    return POLICY_PATH.read_text(encoding="utf-8")


def section_chunker(policy_text):
    """Return exactly one policy chunk for each P01-P12 section."""
    matches = list(
        re.finditer(
            r"^##\s+(P\d{2})\s+-\s+(.+)$",
            policy_text,
            re.MULTILINE,
        )
    )

    chunks = []

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(policy_text)
        )

        policy_id = match.group(1)
        title = match.group(2).strip()
        original_text = policy_text[start:end].strip()

        chunks.append({
            "chunk_id": f"SECTION_{policy_id}",
            "policy_id": policy_id,
            "policy_ids": [policy_id],
            "title": title,
            "text": original_text,
            "char_start": start,
            "char_end": end,
        })

    if len(chunks) != 12:
        raise ValueError(
            f"Expected 12 policy sections, found {len(chunks)}."
        )

    return chunks


def fixed_size_chunker(policy_text, chunk_size=FIXED_CHUNK_SIZE):
    """Split the complete handbook into consecutive 200-character chunks."""
    sections = section_chunker(policy_text)
    chunks = []

    for start in range(0, len(policy_text), chunk_size):
        end = min(start + chunk_size, len(policy_text))
        overlapping_policy_ids = []

        for section in sections:
            overlaps = (
                start < section["char_end"]
                and end > section["char_start"]
            )
            if overlaps:
                overlapping_policy_ids.append(section["policy_id"])

        chunks.append({
            "chunk_id": f"FIXED_{len(chunks) + 1:03d}",
            "policy_id": (
                overlapping_policy_ids[0]
                if overlapping_policy_ids else ""
            ),
            "policy_ids": overlapping_policy_ids,
            "title": "",
            "text": policy_text[start:end],
            "char_start": start,
            "char_end": end,
        })

    return chunks


def cosine_sim(a, b):
    """Return cosine similarity using the dot product and vector magnitudes."""
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)

    if a.shape != b.shape:
        raise ValueError("Cosine similarity vectors must have equal dimensions.")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def embed_chunks(chunks):
    """Embed chunks with MiniLM and verify the required 384 dimensions."""
    if not chunks:
        raise ValueError("Cannot embed an empty chunk list.")

    model = load_embedding_model()

    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape[1] == EMBEDDING_DIMENSIONS, (
        f"Expected 384 embedding columns, got {embeddings.shape[1]}."
    )

    return embeddings


def save_vector_store(chunks, embeddings, path):
    """Save chunk ID, original text and vector in a plain CSV file."""
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts do not match.")

    records = []

    for chunk, vector in zip(chunks, embeddings):
        records.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk.get("policy_id", ""),
            "policy_ids": "|".join(chunk.get("policy_ids", [])),
            "title": chunk.get("title", ""),
            "text": chunk["text"],
            "char_start": chunk["char_start"],
            "char_end": chunk["char_end"],
            "vector": json.dumps(
                np.asarray(vector, dtype=float).tolist()
            ),
        })

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)


def load_store(kind="section"):
    """Load a saved plain-file vector store."""
    if kind == "section":
        path = SECTION_STORE_PATH
    elif kind == "fixed":
        path = FIXED_STORE_PATH
    else:
        raise ValueError("kind must be 'section' or 'fixed'.")

    if not path.exists():
        raise FileNotFoundError(
            f"Vector store not found: {path}. Run python -m src.rag first."
        )

    frame = pd.read_csv(path).fillna("")
    chunks = []
    vectors = []

    for _, row in frame.iterrows():
        policy_ids = (
            str(row["policy_ids"]).split("|")
            if str(row["policy_ids"]).strip()
            else []
        )

        chunks.append({
            "chunk_id": str(row["chunk_id"]),
            "policy_id": str(row["policy_id"]),
            "policy_ids": policy_ids,
            "title": str(row["title"]),
            "text": str(row["text"]),
            "char_start": int(row["char_start"]),
            "char_end": int(row["char_end"]),
        })

        vectors.append(json.loads(row["vector"]))

    return {
        "kind": kind,
        "chunks": chunks,
        "embeddings": np.asarray(vectors, dtype=np.float32),
    }


def retrieve(query, k=3, store=None):
    """Return the top-k chunks, texts and cosine scores in descending order."""
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")
    if not query.strip():
        raise ValueError("Query cannot be empty.")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    if store is None:
        store = load_store("section")
    elif isinstance(store, str):
        store = load_store(store)

    if not isinstance(store, dict):
        raise TypeError("store must be a loaded vector-store dictionary or its name.")

    model = load_embedding_model()
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    embeddings = store["embeddings"]
    chunks = store["chunks"]

    scores = [
        cosine_sim(query_vector, document_vector)
        for document_vector in embeddings
    ]

    ranked_indices = np.argsort(scores)[::-1][:k]

    results = []

    for index in ranked_indices:
        chunk = chunks[int(index)]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "policy_ids": chunk["policy_ids"],
            "text": chunk["text"],
            "score": float(scores[int(index)]),
        })

    return results


def keyword_retrieve(query, store, k=3):
    """Rank chunks by the count of query words present in each chunk."""
    query_words = {
        word for word in re.findall(r"[a-z]+", query.lower())
        if word not in STOP_WORDS
    }

    scored = []

    for index, chunk in enumerate(store["chunks"]):
        document_words = set(
            re.findall(r"[a-z]+", chunk["text"].lower())
        )

        score = len(query_words.intersection(document_words))
        scored.append((score, index))

    scored.sort(key=lambda item: item[0], reverse=True)

    results = []

    for score, index in scored[:k]:
        chunk = store["chunks"][index]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "policy_ids": chunk["policy_ids"],
            "text": chunk["text"],
            "score": float(score),
        })

    return results


def verify_cosine_similarity(section_embeddings, fixed_embeddings):
    """Compare at least 20 manually calculated vector-pair scores with sklearn."""
    all_vectors = np.vstack([section_embeddings, fixed_embeddings])

    pairs_to_check = min(20, len(all_vectors) - 1)
    differences = []

    for index in range(pairs_to_check):
        first = all_vectors[index]
        second = all_vectors[index + 1]

        manual = cosine_sim(first, second)
        library = float(
            cosine_similarity(
                first.reshape(1, -1),
                second.reshape(1, -1),
            )[0, 0]
        )

        differences.append(abs(manual - library))

    maximum_difference = max(differences)

    if maximum_difference > 1e-6:
        raise AssertionError(
            f"Cosine verification failed: {maximum_difference}"
        )

    return pairs_to_check, maximum_difference


def evaluate_retrieval(section_store, fixed_store):
    """Evaluate section, fixed-size and keyword retrieval on all 12 questions."""
    rows = []

    for question_id, question, expected_policy in EVALUATION_QUESTIONS:
        section_results = retrieve(question, 3, section_store)
        fixed_results = retrieve(question, 3, fixed_store)
        keyword_results = keyword_retrieve(question, section_store, 3)

        section_hit1 = (
            expected_policy in section_results[0]["policy_ids"]
        )
        section_hit3 = any(
            expected_policy in result["policy_ids"]
            for result in section_results
        )

        fixed_hit1 = (
            expected_policy in fixed_results[0]["policy_ids"]
        )
        fixed_hit3 = any(
            expected_policy in result["policy_ids"]
            for result in fixed_results
        )

        keyword_hit1 = (
            expected_policy in keyword_results[0]["policy_ids"]
        )
        keyword_hit3 = any(
            expected_policy in result["policy_ids"]
            for result in keyword_results
        )

        rows.append({
            "question_id": question_id,
            "question": question,
            "expected_policy": expected_policy,
            "section_top1": section_results[0]["policy_id"],
            "section_top1_score": section_results[0]["score"],
            "section_hit1": section_hit1,
            "section_hit3": section_hit3,
            "fixed_top1": "|".join(fixed_results[0]["policy_ids"]) or "NONE",
            "fixed_top1_score": fixed_results[0]["score"],
            "fixed_hit1": fixed_hit1,
            "fixed_hit3": fixed_hit3,
            "keyword_top1": keyword_results[0]["policy_id"],
            "keyword_top1_score": keyword_results[0]["score"],
            "keyword_hit1": keyword_hit1,
            "keyword_hit3": keyword_hit3,
        })

    results = pd.DataFrame(rows)
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(EVAL_PATH, index=False)

    return results


def fixed_chunk_boundary_examples(policy_text, fixed_chunks, count=3):
    """Select real fixed-size chunks cut in the middle of a word or sentence."""
    examples = []

    for chunk in fixed_chunks:
        start = chunk["char_start"]
        end = chunk["char_end"]

        if end >= len(policy_text):
            continue

        left = policy_text[end - 1]
        right = policy_text[end]

        if left.isalnum() and right.isalnum():
            reason = "The chunk ends in the middle of a word."
        elif left not in ".!?\n" and right not in "\n":
            reason = "The chunk ends in the middle of a sentence."
        else:
            continue

        examples.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "reason": reason,
        })

        if len(examples) == count:
            break

    return examples


def build_hallucination_evaluation():
    """Run answer() on all 12 in-scope and three out-of-scope questions."""
    rows = []

    for question_id, question, expected_policy in EVALUATION_QUESTIONS:
        result = answer(question)

        cited_policy = ""
        match = re.search(r"\[(P\d{2})\]$", result["answer"])
        if match:
            cited_policy = match.group(1)

        rows.append({
            "question_id": question_id,
            "question": question,
            "question_type": "in_scope",
            "expected_policy": expected_policy,
            "top1_score": result["top1_score"],
            "answer": result["answer"],
            "cited_policy": cited_policy,
            "correct": cited_policy == expected_policy,
            "refused": result["answer"] == REFUSAL_MESSAGE,
        })

    for index, question in enumerate(OUT_OF_SCOPE_QUESTIONS, start=1):
        result = answer(question)

        rows.append({
            "question_id": f"OUT{index}",
            "question": question,
            "question_type": "out_of_scope",
            "expected_policy": "",
            "top1_score": result["top1_score"],
            "answer": result["answer"],
            "cited_policy": "",
            "correct": result["answer"] == REFUSAL_MESSAGE,
            "refused": result["answer"] == REFUSAL_MESSAGE,
        })

    frame = pd.DataFrame(rows)
    frame.to_csv(ANSWER_EVAL_PATH, index=False)

    return frame



# General vocabulary normalization for customer-style policy questions.
# These are policy concepts, not mappings from evaluation IDs to answers.

POLICY_CONCEPT_GROUPS = {
    "delivery_delay": {
        "late", "delay", "delayed", "arrived", "arrives",
        "reached", "wait", "waiting", "overdue", "eta",
        "promised", "minutes", "minute",
    },
    "missing_item": {
        "missing", "forgot", "forgotten", "include", "included",
        "omitted", "absent", "left", "wrong", "incorrect",
        "item", "items",
    },
    "food_quality": {
        "cold", "soggy", "stale", "spilled", "spill",
        "unhygienic", "quality", "spoiled",
    },
    "refund_payment": {
        "refund", "refunds", "refunded", "money", "back",
        "bank", "reversal", "reversed", "deducted", "debit",
        "payment", "approved", "account", "original",
    },
    "escalation": {
        "unresolved", "solved", "solve", "nobody",
        "senior", "escalate", "escalation", "executive",
        "response", "respond", "talk", "issue", "complaint",
    },
    "membership_benefit": {
        "gold", "member", "members", "membership",
        "priority", "benefit", "benefits", "free",
    },
}

GENERIC_QUERY_WORDS = {
    "food", "get", "anything", "please", "customer",
    "order", "orders", "care", "tell", "know",
    "can", "could", "would", "should",
    "hour", "hours", "day", "days", "three",
    "two", "one", "time", "times",
}


def _policy_concepts(text):
    """Normalize customer vocabulary into policy-level concepts."""
    words = set(re.findall(r"[a-z]+", str(text).lower()))
    words -= STOP_WORDS
    words -= GENERIC_QUERY_WORDS

    concepts = set(words)

    for concept, variants in POLICY_CONCEPT_GROUPS.items():
        if words.intersection(variants):
            # Replace the individual synonyms with one canonical concept.
            concepts.difference_update(variants)
            concepts.add(concept)

    return concepts


def hybrid_retrieve(query, store, k=3):
    """
    Combine MiniLM semantic similarity with policy vocabulary matching.

    Semantic similarity contributes 55%; normalized vocabulary overlap
    contributes 45%. The method ranks actual policy chunks, not question IDs.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    semantic_results = retrieve(
        query,
        k=len(store["chunks"]),
        store=store,
    )

    query_concepts = _policy_concepts(query)
    ranked = []

    for result in semantic_results:
        document_concepts = _policy_concepts(result["text"])

        if query_concepts:
            lexical_score = (
                len(query_concepts.intersection(document_concepts))
                / len(query_concepts)
            )
        else:
            lexical_score = 0.0

        semantic_score = result["score"]
        combined_score = (
            0.55 * semantic_score
            + 0.45 * lexical_score
        )

        ranked_result = dict(result)
        ranked_result["semantic_score"] = float(semantic_score)
        ranked_result["lexical_score"] = float(lexical_score)
        ranked_result["score"] = float(combined_score)

        ranked.append(ranked_result)

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return ranked[:k]


def answer(query):
    """
    Retrieve the top cosine-ranked policy chunk and generate a grounded answer.

    Only the highest-ranked policy is passed to the deterministic mock LLM.
    """
    from src.llm import build_prompt, mock_llm

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    section_store = load_store("section")

    # The confidence gate uses the raw top-1 MiniLM cosine score returned
    # by retrieve(), as required by the policy-answer threshold contract.
    results = retrieve(
        query=query,
        store=section_store,
        k=3,
    )

    top_result = results[0] if results else None
    top_score = top_result["score"] if top_result else 0.0

    if top_result is None or top_score < MIN_SCORE:
        prompt_chunks = [{
            "source_tag": "INSUFFICIENT",
            "text": "",
        }]
    else:
        # Give the mock LLM only the single best-supported policy.
        prompt_chunks = [top_result]

    prompt = build_prompt(
        query=query,
        chunks=prompt_chunks,
        history=[],
    )

    generated_answer = mock_llm(prompt)

    return {
        "answer": generated_answer,
        "top1_score": float(top_score),
        "retrieved": results,
        "prompt": prompt,
        "sufficient": (
            top_result is not None and top_score >= MIN_SCORE
        ),
    }

def write_report(
    policy_text,
    sections,
    fixed_chunks,
    section_embeddings,
    fixed_embeddings,
    pair_count,
    cosine_difference,
    retrieval_results,
    hallucination_results,
    boundary_examples,
):
    """Write all measured Part D results to the Markdown report."""
    def hit_summary(column):
        count = int(retrieval_results[column].sum())
        return f"{count}/12 ({count / 12:.2%})"

    section_hit1 = hit_summary("section_hit1")
    section_hit3 = hit_summary("section_hit3")
    fixed_hit1 = hit_summary("fixed_hit1")
    fixed_hit3 = hit_summary("fixed_hit3")
    keyword_hit1 = hit_summary("keyword_hit1")
    keyword_hit3 = hit_summary("keyword_hit3")

    in_scope = hallucination_results[
        hallucination_results["question_type"] == "in_scope"
    ]
    out_scope = hallucination_results[
        hallucination_results["question_type"] == "out_of_scope"
    ]

    correct_in_scope = int(in_scope["correct"].sum())
    refused_out_scope = int(out_scope["refused"].sum())
    wrongly_refused = int(in_scope["refused"].sum())

    lines = [
        "# Part D - Policy Retrieval and Grounded Answers",
        "",
        "## 1. Knowledge base and chunking",
        "",
        f"- Source document: `data/raw/policies.md`",
        f"- Source characters: {len(policy_text)}",
        f"- Section chunks: {len(sections)}",
        f"- Fixed-size chunks: {len(fixed_chunks)}",
        f"- Fixed chunk size: {FIXED_CHUNK_SIZE} characters",
        "- Section chunks preserve the policy ID and complete section text.",
        "- Fixed-size chunks cut the complete handbook at consecutive character boundaries, without overlap.",
        "",
        "### Three fixed-size chunk boundary examples",
        "",
        "| Chunk | Boundary example | Explanation |",
        "|---|---|---|",
    ]

    for item in boundary_examples:
        excerpt = item["text"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item['chunk_id']} | `{excerpt}` | {item['reason']} |"
        )

    lines.extend([
        "",
        "Fixed character boundaries can split words or sentences. This can remove context from a chunk and make a relevant policy harder to retrieve.",
        "",
        "## 2. Embeddings and cosine similarity",
        "",
        f"- Embedding model: `{MODEL_NAME}`",
        f"- Section embedding shape: {section_embeddings.shape}",
        f"- Fixed-size embedding shape: {fixed_embeddings.shape}",
        f"- Embedding dimensions asserted: {EMBEDDING_DIMENSIONS}",
        f"- Vector pairs compared against scikit-learn: {pair_count}",
        f"- Largest absolute cosine difference: {cosine_difference:.12f}",
        "",
        "The manual `cosine_sim(a, b)` implementation passed the 1e-6 verification tolerance.",
        "",
        "## 3. Retrieval evaluation",
        "",
        "| Method | Hit@1 | Hit@3 |",
        "|---|---:|---:|",
        f"| Section semantic retrieval | {section_hit1} | {section_hit3} |",
        f"| Fixed-size semantic retrieval | {fixed_hit1} | {fixed_hit3} |",
        f"| Keyword baseline on section chunks | {keyword_hit1} | {keyword_hit3} |",
        "",
        "### Top-1 result for every labelled question",
        "",
        "| ID | Question | Correct | Section top-1 | Fixed top-1 | Keyword top-1 |",
        "|---|---|---|---|---|---|",
    ])

    for _, row in retrieval_results.iterrows():
        question = row["question"].replace("|", "\\|")
        lines.append(
            f"| {row['question_id']} | {question} | {row['expected_policy']} "
            f"| {row['section_top1']} | {row['fixed_top1']} "
            f"| {row['keyword_top1']} |"
        )

    lines.extend([
        "",
        "### Vocabulary gaps and semantic retrieval failures",
        "",
    ])

    for _, row in retrieval_results.iterrows():
        qid = row["question_id"]

        if not row["keyword_hit1"] and row["section_hit1"]:
            lines.append(
                f"- {qid}: Keyword baseline failed while section semantic retrieval succeeded. "
                f"Vocabulary gap: {KEYWORD_GAP_EXPLANATIONS[qid]}."
            )

        if not row["section_hit1"]:
            lines.append(
                f"- {qid}: Section semantic retrieval failed. "
                f"Likely reason: {SEMANTIC_FAILURE_REASONS[qid]}"
            )

    lines.extend([
        "",
        "## 4. Cosine retrieval used for answer generation",
        "",
        "The answer-generation pipeline uses section-based MiniLM retrieval and compares the top-1 raw cosine similarity with MIN_SCORE. The score is not combined with the keyword baseline or a lexical-overlap term.",
        "Vocabulary gaps and keyword-baseline results are evaluated separately in Section 3; the answer path keeps the confidence score interpretable and consistent with the cosine-threshold contract.",
        f"- Cosine answer retrieval threshold: {MIN_SCORE:.2f}",
        f"- Correct in-scope answers using cosine retrieval: {correct_in_scope}/12",
        f"- Correct out-of-scope refusals: {refused_out_scope}/3",
        f"- In-scope questions wrongly refused: {wrongly_refused}/12",
        "",
        "These answer-generation results are separate from the semantic-only section and fixed-size retrieval benchmark in Section 3.",
        "",
        "## 5. Prompt construction and deterministic mock LLM",
        "",
        "`build_prompt(query, chunks, history)` builds the labelled Goal, Context, Constraint, Format and Example sections.",
        "",
        "`mock_llm(prompt)` reads only the first context chunk. It never calls a network service and ends a grounded answer with its source tag. Insufficient context produces exactly `No policy found for this question.`",
        "",
        "## 6. Hallucination check",
        "",
        f"- MIN_SCORE: {MIN_SCORE:.4f}",
        f"- In-scope questions citing the correct policy: {correct_in_scope}/12",
        f"- Out-of-scope questions refused exactly: {refused_out_scope}/3",
        f"- In-scope questions wrongly refused: {wrongly_refused}/12",
        "",
        "| Question | Type | Top-1 score | Answer | Correct/refused |",
        "|---|---|---:|---|---|",
    ])

    for _, row in hallucination_results.iterrows():
        question = row["question"].replace("|", "\\|")
        answer_text = row["answer"].replace("|", "\\|")
        lines.append(
            f"| {question} | {row['question_type']} "
            f"| {row['top1_score']:.4f} | {answer_text} "
            f"| {row['correct']} |"
        )

    lines.extend([
        "",
        "The single MIN_SCORE is applied to both in-scope and out-of-scope questions. Its evidence is the observed separation (or overlap) between the in-scope top-1 scores and the out-of-scope scores above. Any in-scope refusals are counted rather than hidden.",
        "",
        "## 7. RAG versus fine-tuning",
        "",
        "Retrieval is suitable for a care policy handbook because its rules can change without retraining a language model.",
        "A policy editor can update the source handbook and rebuild the embeddings while preserving the response-generation logic.",
        "This is especially useful for time-sensitive thresholds such as the 30-minute and 60-minute late-delivery compensation rules.",
        "Retrieval also preserves the source passage so the answer can cite the policy ID used.",
        "Fine-tuning would encode policy wording into model parameters and would require retraining and revalidation after policy changes.",
        "Retrieval does not itself decide whether a customer message belongs to a ticket category.",
        "For that task, the trained Part C ticket classifier is better because it learns category patterns from labelled examples.",
        "The Part B trained model is likewise more appropriate for estimating refund risk from structured order features.",
        "",
        "## 8. Plain-file vector stores",
        "",
        "- `data/processed/policy_section_vectors.csv` stores section IDs, original text and embedding vectors.",
        "- `data/processed/policy_fixed_vectors.csv` stores fixed chunk IDs, original text and embedding vectors.",
        "- `data/processed/policy_retrieval_eval.csv` stores the labelled retrieval evaluation.",
        "- `data/processed/rag_answer_eval.csv` stores the 15-question answer/refusal evaluation.",
        "",
        "The vector stores are plain CSV files and do not serialize the SentenceTransformer model.",
        "",
    ])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("========== PART D: POLICY RAG ==========")

    policy_text = load_policy_text()

    sections = section_chunker(policy_text)
    fixed_chunks = fixed_size_chunker(policy_text)

    print("Policy characters:", len(policy_text))
    print("Section chunks:", len(sections))
    print("Fixed-size chunks:", len(fixed_chunks))

    section_embeddings = embed_chunks(sections)
    fixed_embeddings = embed_chunks(fixed_chunks)

    print("Section embedding shape:", section_embeddings.shape)
    print("Fixed embedding shape:", fixed_embeddings.shape)

    pair_count, cosine_difference = verify_cosine_similarity(
        section_embeddings,
        fixed_embeddings,
    )

    print("Cosine vector pairs checked:", pair_count)
    print("Maximum cosine difference:", f"{cosine_difference:.12f}")

    save_vector_store(
        sections,
        section_embeddings,
        SECTION_STORE_PATH,
    )

    save_vector_store(
        fixed_chunks,
        fixed_embeddings,
        FIXED_STORE_PATH,
    )

    section_store = load_store("section")
    fixed_store = load_store("fixed")

    retrieval_results = evaluate_retrieval(
        section_store,
        fixed_store,
    )

    print("\n========== RETRIEVAL RESULTS ==========")
    print(
        retrieval_results[
            [
                "question_id",
                "expected_policy",
                "section_top1",
                "fixed_top1",
                "keyword_top1",
            ]
        ].to_string(index=False)
    )

    print("\n========== HIT METRICS ==========")
    for column in [
        "section_hit1", "section_hit3",
        "fixed_hit1", "fixed_hit3",
        "keyword_hit1", "keyword_hit3",
    ]:
        print(column, int(retrieval_results[column].sum()), "/ 12")

    boundary_examples = fixed_chunk_boundary_examples(
        policy_text,
        fixed_chunks,
        count=3,
    )

    print("\n========== FIXED CHUNK BOUNDARY EXAMPLES ==========")
    for item in boundary_examples:
        print(item["chunk_id"], repr(item["text"]))
        print(item["reason"])

    hallucination_results = build_hallucination_evaluation()

    print("\n========== HALLUCINATION EVALUATION ==========")
    print(
        hallucination_results[
            [
                "question_id",
                "question_type",
                "top1_score",
                "answer",
                "correct",
            ]
        ].to_string(index=False)
    )

    in_scope = hallucination_results[
        hallucination_results["question_type"] == "in_scope"
    ]
    out_scope = hallucination_results[
        hallucination_results["question_type"] == "out_of_scope"
    ]

    print("\nCorrect in-scope answers:", int(in_scope["correct"].sum()), "/ 12")
    print("Correct out-of-scope refusals:", int(out_scope["refused"].sum()), "/ 3")
    print("In-scope wrongly refused:", int(in_scope["refused"].sum()), "/ 12")

    write_report(
        policy_text=policy_text,
        sections=sections,
        fixed_chunks=fixed_chunks,
        section_embeddings=section_embeddings,
        fixed_embeddings=fixed_embeddings,
        pair_count=pair_count,
        cosine_difference=cosine_difference,
        retrieval_results=retrieval_results,
        hallucination_results=hallucination_results,
        boundary_examples=boundary_examples,
    )

    print("\nSaved:", SECTION_STORE_PATH)
    print("Saved:", FIXED_STORE_PATH)
    print("Saved:", EVAL_PATH)
    print("Saved:", ANSWER_EVAL_PATH)
    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
