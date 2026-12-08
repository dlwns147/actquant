# Pre-audit check (engine, no model call)

- results/per_unit.jsonl is missing: the engine recomputes the verdict from it (one line per unit and arm: {"metric", "group", "unit", "value"})

```verdict
pass: false
blocking:
  - "results/per_unit.jsonl is missing: the engine recomputes the verdict from it (one line per unit and arm: {\"metric\", \"group\", \"unit\", \"value\"})"
```
