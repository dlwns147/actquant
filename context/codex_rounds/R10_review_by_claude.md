# Claude's review of R10_codex.md (metric S = mean over documents of lambda_max(D G D^T / T), G = U^T P U)
Accepted:
- E = D U^T P is exact (final norm output -> unembedding; centering removes the logit constant). The two-position counterexample is valid: every per-position JSD ties while S_A = 2 S_B. So S is not a function of the per-token divergences, and is not a J variant in the closed sense.
- The mechanism controls are the right design: vocabulary-permuted rows (destroys recurrence, keeps norms) and the trace ||E||_F^2 / T on the same forward.
- Links to my derivation (R10_claude section 0): the trace control is the UNWEIGHTED centered logit error. My section 0 says J's blindness is its exp(-m) discount of errors at confident tokens. So the trace control is itself the direct test of my J-blindness claim. If trace beats J, my diagnosis holds; if S beats trace, Codex's recurrence adds to it. One forward gives all three numbers.
Critiques:
1. Anisotropy. G = U^T P U has a very uneven spectrum (unembedding anisotropy, a dominant frequency direction). lambda_max(D G D^T) may track error along that one direction for every config, the same for all, and discriminate poorly. Report the share of the top eigenvalue that lies along G's top eigenvector. If above ~0.9 for all configs, S is a one-direction reading.
2. It is a max over a T x V matrix dominated by the largest error rows. A few outlier positions (punctuation, BOS / massive-activation tokens) can set it. Report the per-document top-position contribution.
3. Efficiency: the exact S needs a full candidate forward like J (no cheaper). The cheap route (FP16 prefix replay) drops cross-layer prefix effects, which Codex itself names as possibly decisive. So S is an effectiveness proposal; the efficiency claim is unproven.
4. Sign blindness (Codex's red team 3) is real: a config that sharpens correct margins is penalized like one that blurs them. Note: J also ignores sign.
Decision: run S + trace + permuted control on the 40 panel configs in one job (cheap: 16 search documents, final-norm hidden states on the last 512 tokens, eigensolve per document). EVR runs separately after Codex's review of it.
