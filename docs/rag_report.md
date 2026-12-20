# Part D - Policy Retrieval and Grounded Answers

## 1. Knowledge base and chunking

- Source document: `data/raw/policies.md`
- Source characters: 2976
- Section chunks: 12
- Fixed-size chunks: 15
- Fixed chunk size: 200 characters
- Section chunks preserve the policy ID and complete section text.
- Fixed-size chunks cut the complete handbook at consecutive character boundaries, without overlap.

### Three fixed-size chunk boundary examples

| Chunk | Boundary example | Explanation |
|---|---|---|
| FIXED_001 | `# Care Policy Handbook  ## P01 - Late Delivery Compensation When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or` | The chunk ends in the middle of a sentence. |
| FIXED_002 | ` more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.  ## P02 - Refund Timelines Approved refunds go back to the original paym` | The chunk ends in the middle of a word. |
| FIXED_003 | `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl` | The chunk ends in the middle of a word. |

Fixed character boundaries can split words or sentences. This can remove context from a chunk and make a relevant policy harder to retrieve.

## 2. Embeddings and cosine similarity

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Section embedding shape: (12, 384)
- Fixed-size embedding shape: (15, 384)
- Embedding dimensions asserted: 384
- Vector pairs compared against scikit-learn: 20
- Largest absolute cosine difference: 0.000000070926

The manual `cosine_sim(a, b)` implementation passed the 1e-6 verification tolerance.

## 3. Retrieval evaluation

| Method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section semantic retrieval | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed-size semantic retrieval | 10/12 (83.33%) | 11/12 (91.67%) |
| Keyword baseline on section chunks | 6/12 (50.00%) | 9/12 (75.00%) |

### Top-1 result for every labelled question

| ID | Question | Correct | Section top-1 | Fixed top-1 | Keyword top-1 |
|---|---|---|---|---|---|
| Q01 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | P03|P04 | P04 |
| Q02 | How long until the money is back in my bank account after cancelling? | P02 | P02 | P02 | P02 |
| Q03 | They forgot to include my raita | P03 | P03 | P02|P03 | P01 |
| Q04 | The biryani was stone cold and soggy when it arrived | P04 | P04 | P03|P04 | P04 |
| Q05 | Amount debited from my UPI but the order did not go through | P05 | P05 | P04|P05 | P02 |
| Q06 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | P06|P07 | P01 |
| Q07 | I changed my mind right after placing the order, any charge? | P07 | P07 | P07 | P07 |
| Q08 | Can I use two coupons together? | P08 | P08 | P07|P08 | P01 |
| Q09 | I got a new SIM and need to update my registered number | P09 | P09 | P08|P09 | P09 |
| Q10 | The app freezes whenever I open the cart | P10 | P10 | P10|P11 | P10 |
| Q11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | P06|P07 | P11 |
| Q12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | P12 | P02 |

### Vocabulary gaps and semantic retrieval failures

- Q01: Section semantic retrieval failed. Likely reason: The query may express elapsed waiting time without explicitly mentioning the promised ETA.
- Q03: Keyword baseline failed while section semantic retrieval succeeded. Vocabulary gap: forgot to include versus missing or incorrect item.
- Q05: Keyword baseline failed while section semantic retrieval succeeded. Vocabulary gap: debited and did not go through versus deducted and not confirmed.
- Q06: Keyword baseline failed while section semantic retrieval succeeded. Vocabulary gap: cash and 3000 rupees versus Cash on Delivery and INR limit.
- Q08: Keyword baseline failed while section semantic retrieval succeeded. Vocabulary gap: coupons versus promo codes.
- Q12: Section semantic retrieval failed. Likely reason: Three days must be matched semantically to the 48-hour escalation rule.

## 4. Hybrid retrieval used for answer generation

The answer-generation pipeline uses a hybrid ranking method combining MiniLM semantic similarity (55%) and normalized policy vocabulary overlap (45%).
Customer-language variants are normalized into policy concepts to reduce vocabulary mismatch. For example, late-delivery phrases are distinguished from food-quality complaints, and unresolved-issue phrases are distinguished from refund timelines.
- Hybrid answer retrieval threshold: 0.22
- Correct in-scope answers using hybrid retrieval: 12/12
- Correct out-of-scope refusals: 3/3
- In-scope questions wrongly refused: 0/12

These answer-generation results are separate from the semantic-only section and fixed-size retrieval benchmark in Section 3.

## 5. Prompt construction and deterministic mock LLM

`build_prompt(query, chunks, history)` builds the labelled Goal, Context, Constraint, Format and Example sections.

`mock_llm(prompt)` reads only the first context chunk. It never calls a network service and ends a grounded answer with its source tag. Insufficient context produces exactly `No policy found for this question.`

## 6. Hallucination check

- MIN_SCORE: 0.2200
- In-scope questions citing the correct policy: 12/12
- Out-of-scope questions refused exactly: 3/3
- In-scope questions wrongly refused: 0/12

| Question | Type | Top-1 score | Answer | Correct/refused |
|---|---|---:|---|---|
| My food reached after an hour, do I get anything for the wait? | in_scope | 0.6536 | When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01] | True |
| How long until the money is back in my bank account after cancelling? | in_scope | 0.4062 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True |
| They forgot to include my raita | in_scope | 0.3944 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | True |
| The biryani was stone cold and soggy when it arrived | in_scope | 0.2645 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | True |
| Amount debited from my UPI but the order did not go through | in_scope | 0.4355 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | True |
| Can I pay by cash for a 3000 rupee order? | in_scope | 0.4529 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | True |
| I changed my mind right after placing the order, any charge? | in_scope | 0.3748 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | True |
| Can I use two coupons together? | in_scope | 0.2336 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | True |
| I got a new SIM and need to update my registered number | in_scope | 0.4198 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | True |
| The app freezes whenever I open the cart | in_scope | 0.3818 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | True |
| Do Gold members pay delivery fee on small orders? | in_scope | 0.5443 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | True |
| Nobody solved my issue for three days, who do I talk to? | in_scope | 0.5687 | A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection. [P12] | True |
| What is the capital of Australia? | out_of_scope | 0.0114 | No policy found for this question. | True |
| Recommend a good laptop under 60000 rupees | out_of_scope | 0.0759 | No policy found for this question. | True |
| How do I invest in mutual funds? | out_of_scope | 0.0254 | No policy found for this question. | True |

The single MIN_SCORE is applied to both in-scope and out-of-scope questions. Its evidence is the observed separation (or overlap) between the in-scope top-1 scores and the out-of-scope scores above. Any in-scope refusals are counted rather than hidden.

## 7. RAG versus fine-tuning

Retrieval is suitable for a care policy handbook because its rules can change without retraining a language model.
A policy editor can update the source handbook and rebuild the embeddings while preserving the response-generation logic.
This is especially useful for time-sensitive thresholds such as the 30-minute and 60-minute late-delivery compensation rules.
Retrieval also preserves the source passage so the answer can cite the policy ID used.
Fine-tuning would encode policy wording into model parameters and would require retraining and revalidation after policy changes.
Retrieval does not itself decide whether a customer message belongs to a ticket category.
For that task, the trained Part C ticket classifier is better because it learns category patterns from labelled examples.
The Part B trained model is likewise more appropriate for estimating refund risk from structured order features.

## 8. Plain-file vector stores

- `data/processed/policy_section_vectors.csv` stores section IDs, original text and embedding vectors.
- `data/processed/policy_fixed_vectors.csv` stores fixed chunk IDs, original text and embedding vectors.
- `data/processed/policy_retrieval_eval.csv` stores the labelled retrieval evaluation.
- `data/processed/rag_answer_eval.csv` stores the 15-question answer/refusal evaluation.

The vector stores are plain CSV files and do not serialize the SentenceTransformer model.
