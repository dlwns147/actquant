## A. Rival mechanisms

**1. Loss of progress memory (leading).** Corrupted KV retrieval, attenuated recurrent writes, or noisy two-bit heads erase evidence that a subproblem was settled. The model reopens it, consuming its remaining budget. HX1017 also forgets stale alternatives, reducing interference enough to outweigh its weak writes. Your forgetting-only experiment strongly supports this second effect.

Prediction: fewer completed solutions reached, more previously resolved claims reconsidered, relatively normal stopping once completion is reached.

**2. Failure to commit.** Memory error distorts the competition between closing and verification at decision points. A correct solution survives internally, but another check wins. HX1017 attenuates the old evidence driving verification, despite increasing superficial copying.

Prediction: comparable arrival at correct solutions, longer delays thereafter, more correct answers subsequently abandoned.

Late BULK offers fall from 0.36 to 0.22 per thousand while conditional closing probability remains 0.357 versus 0.369. This favors lost opportunities, although an offer defined by closing probability cannot independently establish semantic progress.

## B. Decide from records

Blindly annotate candidate answers, completed derivations, reopened settled claims and genuinely new checks. Use task-specific answer normalization and gold checking. For each paired prompt/seed estimate:

- Probability of reaching a correct candidate by each token budget.
- Cumulative incidence of closing versus retracting within 512 tokens thereafter.
- At independently annotated completion boundaries, closing probability and verification-marker probability, where logged.

Bootstrap prompts, retaining all arms together. Separate KV’s common-prefix positions through first divergence from subsequent behavioral differences. Sampled-token log-probabilities alone cannot recover unchosen alternatives.

## C. One cheapest intervention

**Force `</think>` once.** Randomly select 64 paired prompts per experiment, stratified by task. At 14,336 tokens for KV and 12,288 for state, reuse saved prefixes still open in both compared arms. Compare existing natural continuations with forced closure followed by up to 256 answer tokens, unchanged bits and decoding.

Measure paired recovery of gold accuracy relative to NOSW/exact, including HX1017.

- Equal forced accuracy despite natural deficits undermines loss of solution availability.
- Persistent forced deficits undermine pure commitment failure.

Forced answering can itself solve problems. Check agreement with pre-intervention candidates. This tests accessible solutions, not which memory circuit failed.

## D. Artefacts

Survivor selection, overlapping eight-grams, sparse offers, undefined bootstrap intervals and divergent sampling confound mediation. Late BULK’s displayed conditional difference −0.373 contradicts the marginal +0.012. Audit denominators. Accuracy loss exceeds excess caps by 4.14 points.

## E. Closest work

[Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://sanaelotfi.github.io/blog/quantized-reasoning-models/) and [Extreme Low-Bit Inference in Reasoning Models](https://arxiv.org/abs/2606.02011) directly address rechecking and commitment failure. Neither establishes your storage-specific mechanism.

LEADING — Lost progress competing with beneficial forgetting.  
DECIDE FROM RECORDS — Separate solution arrival from commitment.  
INTERVENTION — Paired forced closure at unchanged widths.  
ARTEFACT RISK — Survivor conditioning and circular offer definitions.