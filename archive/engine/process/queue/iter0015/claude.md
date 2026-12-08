Summary: The PI's latest directives give priority to new search metrics and search methods derived from theory. They name C-0039 and C-0042 as the threads that need GPU proofs of concept (PoCs) now, and also ask for a PoC for T07. In this vote, T10 and T11 get high priority, and T07 and main stay high. The diagnostic threads T01–T05 drop to low or stay paused. T06 stays paused because the PI said C-0034 must be restated as a derived quantity or dropped. T08 and T09 stay at normal priority. I'm not proposing to stop any thread, because none has been answered elsewhere and none duplicates another.

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "Main holds the active experiment E-0012 (re-scoring archived answers under the fresh six-task panel). That result decides whether the knapsack baseline's historical wins at 5.155 and 5.762 GiB still stand, and every metric thread is judged against them."
  - id: T01
    priority: low
    action: keep
    reason: "The per-pair class-offset explanation of the knapsack's TREC coarse gain is a diagnostic on a panel with no fresh items, and the PI ranked such diagnostics below new metric and method threads."
  - id: T02
    priority: low
    action: pause
    reason: "The question of whether compression improves TREC coarse question ordering is a diagnostic on a panel with no fresh items. Nothing new has arrived that would justify spending slots on it now."
  - id: T03
    priority: low
    action: keep
    reason: "Repeating queries to narrow archived intervals costs almost nothing but only refines old estimates, so it should not compete with the new metric threads."
  - id: T04
    priority: low
    action: pause
    reason: "The calibration-draw sensitivity check is a diagnostic. It can wait until a new search metric exists that it would apply to."
  - id: T05
    priority: low
    action: keep
    reason: "Whether search seeds select different near-tied configurations is a property of the search procedure, not a new metric, so the PI's directive ranks it below metric and method threads."
  - id: T06
    priority: low
    action: pause
    reason: "The PI ruled that C-0034 (lower key bits predict retrieval loss) is a monotone heuristic. It must be restated as a derived quantity before the thread uses any resources."
  - id: T07
    priority: high
    action: keep
    reason: "The PI asked for a GPU proof of concept comparing a uniform feasible sample with the knapsack on fresh six-task items. It is a cheap test of whether a small candidate pool plus noise hides better configurations, which would change how every search method is judged."
  - id: T08
    priority: normal
    action: keep
    reason: "Per-module precision thresholds are a mechanistic model of how quantization error damages benchmarks, and that model could yield a derived search metric, but it is not one of the PoCs the PI named."
  - id: T09
    priority: normal
    action: keep
    reason: "Testing whether compression corrects mistakes in the FP16 reference model is needed to interpret any win over FP16. It is still a diagnostic, so it ranks below the named metric threads."
  - id: T10
    priority: high
    action: keep
    reason: "The PI asked for an immediate GPU proof of concept of this benchmark-free search metric. It measures compression error energy in the directions that separate the model's top competing answers (C-0039)."
  - id: T11
    priority: high
    action: keep
    reason: "The PI asked for an immediate GPU proof of concept of this reference-free search metric. It measures whether the model's answer stays the same when inputs are shuffled in ways that should not change the answer (C-0042)."
```