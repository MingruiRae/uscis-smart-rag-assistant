# Demo questions (A9) — retriever: hybrid, top-k: 5, real backend

1. [cross_form] I'm an H-4 spouse sending my work permit application in the same package as my green card application. Which eligibility category goes on the I-765?  → answers (c)(9)
2. [cross_form] Do derivative T family members need to apply for a separate work permit while their adjustment of status is pending?  → answers yes, with I-765
3. [exact] What is concurrent filing of Form I-485?  → answers
4. [paraphrase] If I don't show up to pick up the decision on my asylum case, what happens to the waiting period for my work permit?  → answers (180-day EAD clock stops)
5. [out_of_scope] How do I renew my U.S. passport?  → abstains (model_insufficient)
6. [out_of_scope] How long is USCIS currently taking to process work permit applications?  → abstains (low_score: threshold check; no_verify would answer)

Avoid: "Under what three conditions ... authorized to work ..." — sentence-level NLI drops the middle condition, answer reads incomplete (error case for C8).
Warm-up: ask all six once before presenting (first query loads models).
