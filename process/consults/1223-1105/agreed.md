# Agreed (Codex answer.md; my position written before it)
- Letter case and KV2 are side issues. Letter case only shows that compression makes confident, directional mistakes. KV stays at 3 bit until the cause is known.
- Root question: from an identical prefix, how does the state error change continue-or-stop, and is it by the stop probability itself or by what is written instead?
- Dependent variable: the chance of closing within the next H tokens from the same prefix (V_H), apart for prefixes with and without the answer already stated. Not accuracy, not KL.
- Study: feed two plans the same tokens; build next-token distributions from h = p(</think>) of one and r = the rest from the other (2 x 2). Beside it, signed state error (+e and -e) into the exact row.
- A width rule comes only after the mediator is known, and must predict held-out joint interventions first.
# From me, taken in
- Start with matched prefixes: if h and r do not differ there, the cause is the path of text.
# Open
- Codex leans to a directional effect; not decided between stop bias and changed path.
- My earlier reading "the model is surer when it stops" conditions on having stopped: withdrawn as an explanation (it cannot separate the two).
- HG7 / HX1017 / DB7 gap must appear within H = 1,024, else the study is uninformative.
