# R17 — minimal PoC design for H1 (answer-name preference; mechanism test only; sealed, for review before any code runs)
Hypothesis under test: at 5.762 the knapsack's ICL advantage (38 vs 5 uniquely correct, first token saturated) is a NAME-PREFERENCE effect. Some s0le errors follow a particular answer name (a prior on specific label strings) rather than the demonstrated mapping. Alternative: a DECISION error that follows the meaning (the wrong class).
Facts used: HELMET ICL tasks (banking77, clinic150, trec coarse / fine) already present labels as arbitrary numeric ids (e.g. '42'). The prompt's demos and the query use the same id set.
Design:
- Items: the 200 HELMET-200 items of the four ICL tasks at 16K. These are verdict items, used ONLY as a mechanism diagnosis (never for calibration or selection).
- Configs: FP16, s0le:6, finals:13 (5.762, unchanged), plus s0le:3, finals:7 (5.155) as replication. No hybrids.
- Renamings: per item, K = 4 bijections pi_k of the id set, drawn by seed (k = 0 is the identity). Each id is substituted consistently in the demos and the gold. Ids keep the same token-length class (map ids to ids with the same number of digits) to control tokenization.
- Score: for each config, item and renaming, the probability of every legal complete label string (teacher-forced, real cache path), normalised over the legal set. The predicted label = argmax.
  - On items where a config errs under renaming k, classify the error:
    - NAME-following: the predicted string equals the string it predicted under the identity, i.e. the same name now meaning a different class;
    - MEANING-following: the predicted class equals the class it predicted under the identity;
    - other.
- Prediction (committed): s0le's errors are more NAME-following than the knapsack's. NAME share minus MEANING share is larger for s0le by >= 0.10 at 5.762 and in the same direction at 5.155. FP16 shows a small NAME share (< 0.15).
- Falsifier: s0le's extra errors are MEANING-following, or both configs show the same NAME share (difference CI includes 0) -> the identity effect is not name preference.
- Token / logit readings: complete-label log-odds (gold vs best wrong) per renaming. Does the s0le-knapsack gap shrink or grow under renaming? Name prior strength = mean over items of the variance across renamings of the log-prob of each fixed string.
- Cost: 5 configs x 4 tasks x 200 items x 4 renamings x |legal labels| teacher-forced continuations. Many labels per item (77 / 150 classes) -> score the label set with ONE forward per candidate label using the cached prefill; |labels| up to 150 makes this heavy. Restrict to the labels that appear in that prompt's demos (the legal set) and batch them. Estimated 3-5 L40S-h. Probe only (L40S allowed for probes).
Open design questions for the reviewer:
(a) Is numeric-id permutation a fair bijection, given that some ids may carry pretraining priors ('1', '42')?
(b) Is restricting to items where a config errs a selection bias?
(c) Is this admissible: verdict items for diagnosis only, no metric derived from it?

## Literature check (12-02 09:3x, web search; abstracts / snippets only)
- ICL label bias is established for FULL-precision models:
  - majority-label and recency bias (Zhao et al. 2021);
  - domain-label bias (Fei et al. 2305.19148);
  - contextual-prior calibration (surprise calibration 2506.12796, EMNLP 2025);
  - directional label bias in LLM-as-judge (2611.26881, preprint).
- QK of in-context heads as metric learning: 2402.02872.
- Found nothing on how QUANTIZATION or a mixed-precision ALLOCATION changes those label priors. The gap R17 targets (an allocation-dependent shift of answer-name preference) appears open.
- Implication: the calibration literature's estimate of a label prior (e.g. a content-free input) could serve as a benchmark-free prior reading. That is a candidate follow-up only if R17 supports the mechanism.
