# Goal change and baseline reset: opposing advice (read-only, web search allowed)

The user proposes (CHARTER.md §1.1, G-31): fix weights first at the best quantizer (W4 AWQ variant), then optimize only
the runtime memory that grows with batch x length: (a) dynamic KV allocation / quantization (per layer / head / token /
over generation time), (b) joint KV + recurrent-state optimization on hybrid models (Qwen3.5-4B: 8 full-attention
layers, 24 Gated DeltaNet layers). Primary regime: long reasoning (32K thinking, MATH-like), batch as a memory axis.
Our records: HISTORY.md, experiments/index.md, process/observations.md (latest lines first), the 2026-12-10 survey.

Answer, with citations you checked today (title, arXiv id, section / table):
1. Is the goal change sound for a research contribution and for deployment? Name the strongest objection and what
   evidence in our records supports or weakens it (e.g. dense KV2 near-free on MATH 16K in E-0085; hybrid KV4 -10.5
   and PACE48 state cost in E-0096 p3).
2. The baseline set for (a), fixed weights: the strongest published dynamic / mixed-precision KV methods applicable to
   long generation (static per-layer, per-head, per-token importance, progressive / time-varying), with code
   availability and whether they fit a packed batch-invariant engine. Rank the 3-5 that a reviewer would require.
3. The baseline set for (b): published hybrid / SSM state + KV quantization or allocation methods (e.g. HybridQuant,
   GGA, PACE, Quamba-family) and which to require.
4. The equal-memory unit and the benchmark regime that would make a win convincing (what peak, which batch x length).
5. What in our current queue (E-0096 locked hybrid KV table, E-0097 per-layer KV knapsack with a long-trace score,
   PI-18r2 conditional vs independent KV/state scoring) fits, needs re-baselining, or should stop.
End with one fenced block:
```advice
goal_sound: yes|no|with_changes
changes: []
baselines_a: []   # ranked, each {name, arxiv, why, code}
baselines_b: []
regime: ""
queue: []         # {item, keep|rebaseline|stop, why}
```
