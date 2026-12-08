# Blocking issues from the engine's pre-audit check (round 1)

- exec-report does not say the sanity / known-answer test passed (sanity_test_passed: true)
- results/per_unit.jsonl is missing: the engine recomputes the verdict from it (one line per unit and arm: {"metric", "group", "unit", "value"})
- results/metrics.json is missing (needed for the preregistered predictions)
