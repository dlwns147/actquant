**Recommendation: step 299 can go ahead, but change two things first. Most important, the plan rests on "no order of cuts could remove this damage", and its own records contradict that.**

**1. Answer the user's question of 13:53 with the end-state numbers before treating the order as exhausted.** The user asked why every round concludes that searching over the cut order gains nothing, and what happened to the whole-model score. The plan treats the question as closed (p149.plan.diff:8–9: "the ORDER is exhausted (step 294, 80 queues)"). But all 80 queues were changes to X's own price: 19 directions up and down, plus mixes. They were judged on 16 texts, at one cap (N4 .50), against a 3 % KL bar (results.jsonl:466–468). That shows X sits at a local optimum of its own price. It does not show that no order can do better. Other records point the other way:
- The price fitted on random joint cuts beat X's at the late, expensive end: −23 % [−29, −18] KL at the end state of cap .50, and −29 % at 8 MB. It was dropped only because it lost at 2–6 MB (results.jsonl:402).
- The refit price did the same: −15.9 % [−19.5, −12.2] at the N8 end (results.jsonl:405).
- The whole-plan KL orders answer loss at .905. X's gradient price orders it at .05 (results.jsonl:400).

So a different order did lower the late damage. What was never tried is a split queue: X's price early, the whole-plan price for the late cuts.

**Cheapest decisive test:** one real gradual queue on the 40 unseen texts at N4 and N8 .50, with X up to half of the freeable bytes and the 236a price after that. Score it by the KL of the last half of the queue, the same measure step 299 uses. Both price sets already exist.
- If it gets ≥ 10 % below X, the order is not exhausted. The whole-plan score becomes the method's late stage, which is what the user's "전체 모델 점수" points to.
- If it fails, step 299's premise holds and the user gets a real answer to their question.

**2. Judge step 299 by reach, not only by KL at a fixed plan.** The plan's own settled record says there is little room left in answers at the last plan: those heads sit at 2 bit for only 60–85 real tokens, and at .50 "what is left is reach" (plan line 8). Rounding once in 9 writes keeps the same bytes, so it can only pay in answers if it makes 2-bit cheap enough for the queue to go further before memory is full.
- The GO bar should therefore include the reach measure: prices re-taken under the new rounding, a real gradual queue, and tokens reached before the cap. The plan currently puts that after the KL gate.
- The user's codec rule (G-97) requires hardware friendliness. X already runs at 6.4 steps/s against the rivals' 14 (results.jsonl:447), so step 299 should report its added operations and its tok/s next to X.

**3. The decision most likely to be wrong** is the one above: reading "80 queues near X failed" as "no order works", and building the next step on it. The user is doubting exactly this.

**Question for the user:** the plan says rounding once in 9 writes is made of published parts (PACE, LeapQuant). Would a codec change like that count as the solution you asked for, or does the solution have to sit in the score and the search?

The rest is on course. 9B is stopped as the user ordered (13:44), and step 299 went to Codex, Gemini and Claude separately before the decision, as asked at 13:47.
