# Pre-audit check (engine, no model call)

- `pooled_concordance_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `pooled_lower95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `minimum_target_or_map_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `bridge_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `pooled_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `bridge_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `fp16_reversal_detected` has fewer units than the prereg's Size (128): passage_order: 1 - run the registered size or report the deviation

```verdict
pass: false
blocking:
  - "`pooled_concordance_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`pooled_lower95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`minimum_target_or_map_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`bridge_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`pooled_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`bridge_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation"
  - "`fp16_reversal_detected` has fewer units than the prereg's Size (128): passage_order: 1 - run the registered size or report the deviation"
```
