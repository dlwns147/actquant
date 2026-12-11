# Novelty check (read-only; search the web through 2026-12-12, newest first)
The file prereg.md is a PoC about hybrid linear-attention models (Qwen3.5 Gated DeltaNet + full attention): at a fixed
budget, is the accuracy cost per byte freed of compressing the RUNNING recurrent state vs compressing the KV cache a
function of sequence length (state dominates memory for short sequences, KV for long ones)?
Answer only this: has any paper (or code release, blog, OpenReview) already measured or modelled (1) the accuracy cost of
recurrent-state compression vs KV compression per byte, (2) as a function of sequence / generation length, (3) or a joint
KV + state byte allocation that changes with length or across requests? Check at least: HybridQuant arXiv:2611.38968,
StateTier / Run Exact Rest Compressed arXiv:2612.07603, ElasticKV 2609.33536, ReplaySSM 2610.13778, STEPQuant 2609.38169,
LeapQuant 2609.38166, DAMP 2608.27513, 2610.15139, 2609.30950, Lost in Rounding 2611.12127, Quamba / Quamba2, Marconi,
Jamba / Nemotron-H serving papers, vLLM / SGLang hybrid cache managers, and anything newer. For each relevant hit quote
the passage (section / table) and say which of (1)-(3) it covers and in which setting (model, task, teacher-forced or
free generation, lengths). End with a verdict block:
```novelty
covered: [list of (1)/(2)/(3) already covered, with the paper id]
open: one paragraph on what exactly remains unmeasured
closest: paper id + passage
```
