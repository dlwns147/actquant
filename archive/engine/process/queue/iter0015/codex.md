Give highest priority to checking whether the historical winner met its memory limit and to evaluating two benchmark-free search metrics, one based on errors between competing answers and one based on answer stability. [INFER] The experiment register lists both metric pilots as running, so their threads can use those outputs without launching duplicate runs. [OBS:STATE.yaml] Testing how often a random allocation matches the baseline also has high value because it can guide how much to invest in generating candidates versus ranking them. [INFER]

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "Recounting bytes and rescoring archived answers under both benchmark panels costs no graphics processor time and checks whether the historical winner remains a valid equal-memory comparator. [INFER]"
  - id: T01
    priority: low
    action: keep
    reason: "The running label-preference test can establish whether a fixed shift explains the question-classification gain, but its conclusion applies to one task. [INFER]"
  - id: T02
    priority: low
    action: pause
    reason: "The running label-preference test already checks whether compression changes the ordering of questions within class pairs, so its result can narrow the need for a separate ranking study. [INFER]"
  - id: T03
    priority: low
    action: keep
    reason: "Resampling repeated questions together uses archived scores and can show whether the historical lower-budget advantage still excludes zero. [INFER]"
  - id: T04
    priority: low
    action: pause
    reason: "Repeating quantization with fresh calibration samples is easier to justify once the byte recount and panel comparison establish which historical advantage needs a robustness test. [INFER]"
  - id: T05
    priority: normal
    action: keep
    reason: "The running seed comparison can show whether repeated searches select different allocations with similar prose scores, while the registered cost limit makes reuse of archived scores important. [INFER]"
  - id: T06
    priority: low
    action: pause
    reason: "Average attention-key precision is a coarse retrieval predictor, and the thread has yet to derive a search score connecting key quantization error to answer selection. [INFER]"
  - id: T07
    priority: high
    action: keep
    reason: "If the timing pilot supports enough uniform draws, the frequency of allocations matching the knapsack baseline on fresh items can distinguish a scarce supply of competitive candidates from a pool worth ranking more effectively. [INFER]"
  - id: T08
    priority: normal
    action: keep
    reason: "Checking the available bit widths and expected error counts can establish cheaply whether a fixed-memory experiment can distinguish a sharp module cutoff from gradual damage. [INFER]"
  - id: T09
    priority: normal
    action: keep
    reason: "The running comparison of corrected and spoiled answers can show whether matching the full-precision reference penalizes beneficial changes near close decisions. [INFER]"
  - id: T10
    priority: high
    action: keep
    reason: "The running pilot can test whether compression error along directions that separate competing answers predicts correctness well enough to justify using it to rank allocations. [INFER]"
  - id: T11
    priority: high
    action: keep
    reason: "The running shuffle pilot can test whether an allocation that preserves its answers when examples are reordered is also more accurate, a prerequisite for using stability as a search score. [INFER]"
```