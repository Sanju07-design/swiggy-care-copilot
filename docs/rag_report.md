# Part D - Retrieval-Augmented Generation (RAG)

## 1. Objective

Build a local policy question-answering retrieval pipeline that grounds responses
in the Care Policy Handbook and refuses questions when no relevant policy is found.

## 2. Knowledge base

- Source: `data/raw/policies.md`
- Policy sections: 12
- Chunk size: 200 characters
- Chunk overlap: 40 characters
- Number of chunks: 24
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimensions: 384
- Vector store: `models/policy_vector_store.joblib`

## 3. Retrieval methodology

The policy handbook is parsed into policy sections and split into overlapping
text chunks. MiniLM generates dense semantic embeddings. A manually implemented
cosine similarity function ranks chunks against a user's question.

The manual cosine implementation was compared with scikit-learn's cosine
similarity implementation. Maximum observed difference: 0.000000081263.

A keyword-overlap baseline is evaluated against the same in-scope questions.

## 4. Evaluation

- In-scope questions: 12
- Semantic retrieval top-1 accuracy: 100.00%
- Keyword baseline top-1 accuracy: 91.67%
- Out-of-scope questions refused: 3/3
- Initial minimum similarity threshold: 0.4

## 5. Out-of-scope review

The out-of-scope questions are checked separately. The minimum similarity
threshold must be calibrated so all three receive exactly:

`No policy found for this question.`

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
