Goal:
Answer the customer's question using only the supplied policy or memory context.
Customer question: {{QUERY}}

Context:
{{CONTEXT}}

Constraint:
- Answer only from the Context section.
- Do not invent policy rules, amounts, thresholds, timelines, order details or actions.
- Cite the source tag of the first context chunk at the end of the answer.
- A policy source must be cited using its policy ID, such as [P05].
- A memory source must be cited using [MEMORY].
- If Context contains [INSUFFICIENT], or does not contain an answer, say exactly:
  No policy found for this question.
- Keep the answer under 80 words.
- Do not use knowledge from outside the supplied Context.

Format:
Answer: <grounded answer ending with its source tag>

Example:
Customer question: How long does a UPI refund take?
Context:
[P02] Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days.
Answer:
Approved UPI refunds take 2 to 3 business days and are returned to the original payment method. [P02]

Customer question: Can I change the delivery address after dispatch?
Context:
[INSUFFICIENT]
Answer:
No policy found for this question.
