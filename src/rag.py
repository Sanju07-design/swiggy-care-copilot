from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
CHUNKS_PATH = ROOT / "data" / "processed" / "policy_chunks.csv"
EVAL_PATH = ROOT / "data" / "processed" / "policy_retrieval_eval.csv"
STORE_PATH = ROOT / "models" / "policy_vector_store.joblib"
REPORT_PATH = ROOT / "docs" / "rag_report.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

# We will validate this threshold against the out-of-scope test questions.
MIN_SCORE = 0.40

REFUSAL_MESSAGE = "No policy found for this question."


# One test question for each of the 12 policy sections.
IN_SCOPE_QUESTIONS = [
    ("P01", "What compensation do I get if my order arrives late?"),
    ("P02", "How long does a refund take to reach my original payment method?"),
    ("P03", "What should I do if an item is missing from my order?"),
    ("P04", "Can I get a refund if my food arrives cold or spilled?"),
    ("P05", "My payment was deducted but my order was not confirmed. What happens?"),
    ("P06", "What is the maximum order value allowed for cash on delivery?"),
    ("P07", "Can I cancel an order after the restaurant accepts it?"),
    ("P08", "Can I use two promo codes on the same order?"),
    ("P09", "How can I change my registered mobile number?"),
    ("P10", "What should I do if the app keeps crashing?"),
    ("P11", "What benefits do Gold members receive?"),
    ("P12", "What happens when my care ticket remains unresolved for 48 hours?"),
]

OUT_OF_SCOPE_QUESTIONS = [
    "Can I change the delivery address after the food has been dispatched?",
    "Does the app provide restaurant nutritional information?",
    "Can I earn reward points by referring my friends?",
]


def split_policy_sections(policy_text):
    """Extract policy IDs, headings and text from the Markdown handbook."""
    matches = list(
        re.finditer(r"^##\s+(P\d{2})\s+-\s+(.+)$", policy_text, re.MULTILINE)
    )

    sections = []

    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(policy_text)

        policy_id = match.group(1)
        title = match.group(2).strip()
        body = policy_text[start:end].strip()

        sections.append({
            "policy_id": policy_id,
            "title": title,
            "body": body,
        })

    return sections


def create_chunks(sections):
    """Create chunks with a maximum 200-character text length and overlap."""
    chunks = []

    for section in sections:
        prefix = f"{section['policy_id']} - {section['title']}: "
        available_length = CHUNK_SIZE - len(prefix)

        if available_length <= CHUNK_OVERLAP:
            raise ValueError(f"Chunk size is too small for {section['policy_id']}")

        body = section["body"]
        start = 0
        chunk_number = 1

        while start < len(body):
            end = min(start + available_length, len(body))
            body_part = body[start:end].strip()

            if body_part:
                chunks.append({
                    "chunk_id": f"{section['policy_id']}_C{chunk_number}",
                    "policy_id": section["policy_id"],
                    "title": section["title"],
                    "text": prefix + body_part,
                })

            if end >= len(body):
                break

            start = end - CHUNK_OVERLAP
            chunk_number += 1

    return chunks


def manual_cosine_similarity(query_vector, document_vectors):
    """Calculate cosine similarity without using a library implementation."""
    query_vector = np.asarray(query_vector, dtype=float).reshape(1, -1)
    document_vectors = np.asarray(document_vectors, dtype=float)

    numerator = np.dot(document_vectors, query_vector.T).flatten()

    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_vectors, axis=1)

    denominator = document_norms * query_norm
    denominator = np.where(denominator == 0, 1e-12, denominator)

    return numerator / denominator


def keyword_search(query, chunks):
    """Simple keyword-overlap baseline for comparison."""
    stop_words = {
        "the", "a", "an", "is", "are", "i", "my", "me", "do", "does",
        "what", "how", "can", "if", "to", "for", "of", "on", "in",
        "and", "or", "it", "get", "from", "after", "when", "with",
    }

    query_words = {
        word for word in re.findall(r"[a-z]+", query.lower())
        if word not in stop_words
    }

    scores = []

    for chunk in chunks:
        document_words = set(
            re.findall(r"[a-z]+", chunk["text"].lower())
        )
        overlap = len(query_words.intersection(document_words))
        scores.append(overlap / max(len(query_words), 1))

    return int(np.argmax(scores)), float(max(scores))


def retrieve(question, store, min_score=MIN_SCORE):
    """Retrieve the most relevant policy chunk or return the refusal."""
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    model = store["model"]
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    scores = manual_cosine_similarity(
        query_embedding,
        store["embeddings"],
    )

    best_index = int(np.argmax(scores))
    best_score = float(scores[best_index])
    best_chunk = store["chunks"][best_index]

    if best_score < min_score:
        return {
            "answer": REFUSAL_MESSAGE,
            "found": False,
            "score": best_score,
            "chunk": None,
        }

    return {
        "answer": best_chunk["text"],
        "found": True,
        "score": best_score,
        "chunk": best_chunk,
    }


def build_vector_store():
    """Read policy, create chunks and generate persistent embeddings."""
    if not POLICY_PATH.exists():
        raise FileNotFoundError(f"Policy document not found: {POLICY_PATH}")

    policy_text = POLICY_PATH.read_text(encoding="utf-8")
    sections = split_policy_sections(policy_text)

    if len(sections) != 12:
        raise ValueError(
            f"Expected 12 policy sections, found {len(sections)}."
        )

    chunks = create_chunks(sections)

    print(f"Policy sections: {len(sections)}")
    print(f"Policy chunks: {len(chunks)}")
    print(f"Maximum chunk length: {max(len(c['text']) for c in chunks)}")

    model = SentenceTransformer(MODEL_NAME)

    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Verify our manual cosine calculation against scikit-learn.
    sample_query = model.encode(
        ["How long does a refund take?"],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    manual_scores = manual_cosine_similarity(sample_query, embeddings)
    sklearn_scores = cosine_similarity(
        sample_query.reshape(1, -1),
        embeddings,
    )[0]

    max_difference = float(np.max(np.abs(manual_scores - sklearn_scores)))

    print(f"Manual cosine verification difference: {max_difference:.12f}")

    if max_difference > 1e-6:
        raise AssertionError("Manual cosine similarity verification failed.")

    store = {
        "model_name": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunks": chunks,
        "embeddings": embeddings,
        "model": model,
        "cosine_verification_difference": max_difference,
    }

    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(store, STORE_PATH)
    pd.DataFrame(chunks).to_csv(CHUNKS_PATH, index=False)

    print(f"Saved vector store: {STORE_PATH}")
    print(f"Saved policy chunks: {CHUNKS_PATH}")

    return store


def evaluate_retrieval(store):
    """Compare semantic retrieval with keyword search on 15 test questions."""
    rows = []

    test_questions = [
        (question, expected_id, "in_scope")
        for expected_id, question in IN_SCOPE_QUESTIONS
    ]

    test_questions += [
        (question, None, "out_of_scope")
        for question in OUT_OF_SCOPE_QUESTIONS
    ]

    for question, expected_id, question_type in test_questions:
        result = retrieve(question, store)

        semantic_index = int(np.argmax(
            manual_cosine_similarity(
                store["model"].encode(
                    [question],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )[0],
                store["embeddings"],
            )
        ))

        semantic_chunk = store["chunks"][semantic_index]
        keyword_index, keyword_score = keyword_search(
            question, store["chunks"]
        )
        keyword_chunk = store["chunks"][keyword_index]

        rows.append({
            "question": question,
            "question_type": question_type,
            "expected_policy": expected_id or "",
            "semantic_policy": (
                result["chunk"]["policy_id"] if result["found"]
                else "REFUSED"
            ),
            "semantic_score": round(result["score"], 4),
            "semantic_correct": (
                result["found"] and result["chunk"]["policy_id"] == expected_id
                if expected_id else not result["found"]
            ),
            "keyword_policy": keyword_chunk["policy_id"],
            "keyword_score": round(keyword_score, 4),
            "keyword_correct": (
                keyword_chunk["policy_id"] == expected_id
                if expected_id else False
            ),
            "raw_top_semantic_policy": semantic_chunk["policy_id"],
        })

    results = pd.DataFrame(rows)
    results.to_csv(EVAL_PATH, index=False)

    in_scope = results[results["question_type"] == "in_scope"]
    out_scope = results[results["question_type"] == "out_of_scope"]

    semantic_accuracy = float(in_scope["semantic_correct"].mean())
    keyword_accuracy = float(in_scope["keyword_correct"].mean())
    refusal_count = int(
        (out_scope["semantic_policy"] == "REFUSED").sum()
    )

    print("\n========== RETRIEVAL EVALUATION ==========")
    print(f"Semantic top-1 accuracy: {semantic_accuracy:.2%}")
    print(f"Keyword top-1 accuracy:  {keyword_accuracy:.2%}")
    print(f"Out-of-scope refusals:   {refusal_count}/{len(out_scope)}")
    print("\nIndividual question scores:")
    print(results[
        ["question_type", "expected_policy", "semantic_policy", "semantic_score"]
    ].to_string(index=False))

    report = f"""# Part D - Retrieval-Augmented Generation (RAG)

## 1. Objective

Build a local policy question-answering retrieval pipeline that grounds responses
in the Care Policy Handbook and refuses questions when no relevant policy is found.

## 2. Knowledge base

- Source: `data/raw/policies.md`
- Policy sections: {len(split_policy_sections(POLICY_PATH.read_text(encoding="utf-8")))}
- Chunk size: {CHUNK_SIZE} characters
- Chunk overlap: {CHUNK_OVERLAP} characters
- Number of chunks: {len(store["chunks"])}
- Embedding model: `{MODEL_NAME}`
- Embedding dimensions: {store["embeddings"].shape[1]}
- Vector store: `models/policy_vector_store.joblib`

## 3. Retrieval methodology

The policy handbook is parsed into policy sections and split into overlapping
text chunks. MiniLM generates dense semantic embeddings. A manually implemented
cosine similarity function ranks chunks against a user's question.

The manual cosine implementation was compared with scikit-learn's cosine
similarity implementation. Maximum observed difference: {store["cosine_verification_difference"]:.12f}.

A keyword-overlap baseline is evaluated against the same in-scope questions.

## 4. Evaluation

- In-scope questions: {len(in_scope)}
- Semantic retrieval top-1 accuracy: {semantic_accuracy:.2%}
- Keyword baseline top-1 accuracy: {keyword_accuracy:.2%}
- Out-of-scope questions refused: {refusal_count}/{len(out_scope)}
- Initial minimum similarity threshold: {MIN_SCORE}

## 5. Out-of-scope review

The out-of-scope questions are checked separately. The minimum similarity
threshold must be calibrated so all three receive exactly:

`{REFUSAL_MESSAGE}`

Do not treat a low-confidence retrieval as a policy answer.

## 6. Generated artifacts

- `data/processed/policy_chunks.csv`
- `data/processed/policy_retrieval_eval.csv`
- `models/policy_vector_store.joblib`
- `docs/rag_report.md`

## 7. Limitations

The current pipeline retrieves policy text; it does not independently verify
order status or issue refunds. Retrieved policy content should be used as the
evidence for a later answer-generation component. Questions outside the policy
handbook must be refused rather than answered using assumptions.
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"\nSaved evaluation: {EVAL_PATH}")
    print(f"Saved report: {REPORT_PATH}")


def load_vector_store():
    if not STORE_PATH.exists():
        raise FileNotFoundError(
            "Vector store not found. Run `python -m src.rag` first."
        )
    return joblib.load(STORE_PATH)


def main():
    store = build_vector_store()
    evaluate_retrieval(store)

    print("\n========== SAMPLE RETRIEVAL ==========")
    sample_question = "How long does a UPI refund take?"
    result = retrieve(sample_question, store)

    print("Question:", sample_question)
    print("Found:", result["found"])
    print("Score:", round(result["score"], 4))
    print("Retrieved policy:", result["answer"])


if __name__ == "__main__":
    main()
