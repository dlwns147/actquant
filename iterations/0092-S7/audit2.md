# Pre-audit check (engine, no model call)

- exec-report does not say the sanity / known-answer test passed (sanity_test_passed: true)
- `reversal_resolved` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation
- `interaction_dist_lo` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation
- `interaction_abs_hi` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation

```verdict
pass: false
blocking:
  - "exec-report does not say the sanity / known-answer test passed (sanity_test_passed: true)"
  - "`reversal_resolved` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation"
  - "`interaction_dist_lo` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation"
  - "`interaction_abs_hi` has fewer units than the prereg's Size (30): contrast: 1 - run the registered size or report the deviation"
```
