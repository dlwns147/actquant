# Pre-audit check (engine, no model call)

- `overall_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation
- `late_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation
- `overall_no_advantage` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation

```verdict
pass: false
blocking:
  - "`overall_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation"
  - "`late_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation"
  - "`overall_no_advantage` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation"
```
