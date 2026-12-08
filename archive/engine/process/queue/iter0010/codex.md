Give first priority to resampling the archived comparison with repeated questions grouped together. It costs no graphics processing unit time and can change whether the lower-budget advantage is statistically distinguishable from zero. [OBS:threads.yaml] Keep the remaining diagnostics active where they answer distinct questions cheaply, and pause the overlapping question-ordering analysis and the calibration study. These priorities reflect expected information gain; the proposed explanations remain untested. [INFER]

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "Tracing disputed prior uses of evaluation questions can clarify which tasks still have fresh examples while the principal investigator considers the proposed six-task diagnostic. [OBS:threads.yaml]"
  - id: T01
    priority: high
    action: keep
    reason: "Checking archived label scores can show whether a fixed preference for particular answer labels explains the compression gain on question classification, and the same analysis tests whether question ordering changed. [OBS:threads.yaml]"
  - id: T02
    priority: low
    action: pause
    reason: "The fixed-label-preference experiment already measures changes in question ordering, so its result should determine whether a separate class-discrimination study is warranted. [INFER]"
  - id: T03
    priority: high
    action: keep
    reason: "Resampling repeated questions together uses stored scores and directly tests whether the lower-budget advantage of the sensitivity-based allocation still has a confidence interval that excludes zero. [OBS:threads.yaml]"
  - id: T04
    priority: low
    action: pause
    reason: "The hypothesis that changing the quantization calibration sample reverses the allocation advantage has no recorded supporting observation, and the cheaper repeated-question analysis can first establish how precisely that advantage was measured. [INFER]"
  - id: T05
    priority: normal
    action: keep
    reason: "Checking which search results and benchmark scores can be reused will establish whether the registered search-seed comparison fits its compute limit, which the estimated cost of fully uncached searches already exceeds. [OBS:threads.yaml]"
  - id: T06
    priority: normal
    action: keep
    reason: "Counting stored configurations whose key-cache and weight precision rank in opposite orders is a cheap first check of whether the retrieval data can distinguish the two predictors, while the endpoint and memory-matching rule remain flagged for review. [OBS:experiment/prereg.md] [OBS:prev/decision.yaml]"
```