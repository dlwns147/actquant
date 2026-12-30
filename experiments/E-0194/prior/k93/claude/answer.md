```
VERDICT: STOP
The core step is already published, just under other names. You perturb a budget-preserving group allocation, keep the changes that lower output divergence, and check on unseen data. EvoPress does this for weights, EvolKV and MOSAIC for KV budgets. PM-KVQ already cuts KV precision as memory fills. Moving this to a joint state+KV menu in a hybrid is a change of setting. It is a black-box search, not a theory-grounded method, so it does not serve the stated goal.

Closest works (full text opened; sections quoted as the fetch tool summarised them):
- EvoPress, arxiv.org/abs/2410.14649 (2024-10), Sec. 3: an offspring raises one unit's level and lowers another's at a fixed size. Fitness is "the Kullback-Leibler (KL) divergence between the two models" on calibration data, with staged selection. Shared: perturb, then score by divergence, then keep the gains. Differs: weights and parameter count only, no runtime memory.
- EvolKV, arxiv.org/abs/2509.08315 (2025-09), Sec. 3.2: budgets are split into groups of n_g layers and "the KV cache budgets of the current group are updated" only when the task score improves. Sec. 4.3 blames small groups on "overfitting ... to limited optimization training data". Differs: token budgets, not precision; no recurrent state; no online cuts.
- PM-KVQ, arxiv.org/abs/2505.18610 (v2 2026-07), Sec. 3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". Sec. 3.2 ranks blocks by first-order Taylor sensitivity and solves an integer program. Shared: cuts as memory fills. Differs: a gradient proxy instead of replay search; no state.
- 2611.38968 (2026-11), Sec. 2: "We therefore use uniform group quantization within each memory". Sec. 7.2: "We leave a mixed-precision scheme to future work". It shows the joint hybrid menu is open, but only by grid search.

Ids on file:
2410.14649 same (perturb/score step) | 2509.08315 same (group step; precision differs) | 2610.25431 part (search over eviction budgets) | 2509.12019 AMQ part (JSD-scored weight search) | 2611.28318 part (equal-byte GA: NLL gain, ARC-C 156 vs 163/400) | 2605.18475 part (search cost argument) | 2505.18610 part (online-cut step) | 2611.38968 part (joint menu, uniform widths) | 2612.21564 part (KL gains did not carry to accuracy) | 2502.04420 part (layer-wise KV search) | 2610.39931 part (state codec + DP, no KV) | 2603.08727 part (online demotion under a cap) | 2609.07966 different (chosen once at admission) | 2611.35589 different (closed-form Fisher knapsack) | 2512.01953 different (systems sweep) | 2610.15629 different (latency pricing)

Is the need real: yes. Anyone serving a hybrid at W4 under a fixed memory cap needs it. Today they take uniform widths (2611.38968's rule: cut KV first, keep state bits), or PM-KVQ, or GGA+PW's DP. The size of any gain from a search-tuned joint schedule over these is unmeasured. Published search results suggest the divergence proxy may not reach accuracy: 2611.28318 saw an NLL gain with an accuracy loss, and LoopDelta saw KL gains that did not reliably improve accuracy.

Strongest practice to beat: GGA+PW DP on state beside PM-KVQ progressive KV at the same ledger cap (your arms G/N). Second: EvoPress-style level-switch search with KL fitness, run on your joint menu.

Settings (no "Settings:" line, so only those published work sets otherwise):
- Calibration length: PM-KVQ says 2K-token calibration "fails to accurately reflect" key-cache statistics. Your 200 items are length-matched, so this is fine.
- Group size: EvolKV found 8-layer groups best and smaller ones overfit 30 samples. Your price groups and the size of your held-out set should be set with this in mind.
- PM-KVQ widths (inherited, paper uses 16>8>4>2) and the error-feedback omission (inherited) are already noted in your record. The others are not set otherwise in what I opened.

Not opened in full: AMQ, MOSAIC, GAMMA, LoopDelta (notes only). The 2611.38968 PDF did not decode; the HTML version opened.
```
