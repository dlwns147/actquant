Give the main thread first claim on research slots. The principal investigator approved a fresh six-task evaluation, but none of the six specialist threads currently proposes a new search metric or method. [OBS:process/directives.md] [OBS:threads.yaml] Keep the archive checks active where they can resolve a specific question cheaply, and pause work that duplicates those checks or needs a new design. [INFER]

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "With the fresh six-task evaluation approved, the main thread can now propose and split at least three mathematically derived search metrics or methods, each with a falsifier and a small prospective test."
  - id: T01
    priority: low
    action: keep
    reason: "Checking archived label scores first can show whether a fixed shift in class preferences explains the compressed model’s question-classification gain and whether further score collection is needed."
  - id: T02
    priority: low
    action: pause
    reason: "The fixed-preference experiment already measures changes in question ordering for each class pair, so its results can show whether a separate discrimination experiment would add evidence."
  - id: T03
    priority: low
    action: keep
    reason: "Resampling repeated questions together uses stored scores and no graphics processor time to test whether the archived lower-budget advantage still excludes zero."
  - id: T04
    priority: low
    action: pause
    reason: "Repeating quantization with different calibration samples could explain variation in the archived comparison, but the result is unnecessary for designing the first prospective search trials."
  - id: T05
    priority: normal
    action: keep
    reason: "Checking which archived search scores can be reused will establish whether three independent search runs can test seed sensitivity within the 64 GPU-hour experiment limit."
  - id: T06
    priority: low
    action: pause
    reason: "Resume once a model of how key quantization changes retrieval decisions yields a testable quantity beyond mean key bit-width and the proposed test resolves the outstanding endpoint and memory-matching concerns."
```