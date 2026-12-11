# Preregistration — E-A: Is any per-head value screen active in the non-knapsack search?

**In plain words:** Qwen3-8B shares one cached value row among four query heads. If a search screened value-cache settings per head, ignoring interactions between those heads, it could discard a good setting. We read the run manifests and search code of the non-knapsack runs to find out whether any such per-head screen exists. If none does, the shared-error question cannot have changed any past decision and its main experiment is cancelled.

- Type: diagnostic
- Target claims: C-0142, C-0136
- Code change: none
- Depends on: none
- Size: One search procedure; the decision is a yes or no on the existence of a scoring expression, so no seeds are needed. Noise: none.
- Inputs: /login2-data/leesangjun/SJ/actquant/search/search_mckp.py, /login2-data/leesangjun/SJ/actquant/search/second_search_new.py, /login2-data/leesangjun/SJ/actquant/search/baseline_search.py, and the run manifests under /login2-data/leesangjun/SJ/actquant/search/save/awq_table/ for the s0le search (not the knapsack arm). I could not list these from this session, so the engine's input check is the verification.
- Start from: none
- One-item command: none
- Expected fields: per code path, `granularity` (layer | head | whole-model), the `scoring_expression` file and line, and `affected_option` (an example value-cache option it could reject, or null).
- Question: Does any non-knapsack search path score or filter a value-cache option with a per-head term that excludes cross-head interaction?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0142 (no per-head value screen is active) | Every path found is layer-wise or whole-model; `affected_option` is null | A per-head scoring expression that rejects an admissible option is found |

## Design
- Manipulated variable: none (read-only trace).
- Controlled variables: only s0le and other non-knapsack paths are read; knapsack allocations are not opened.
- Strongest simple baseline: not applicable.
- Model / data: code and manifests only.
- Seeds / independent items: not applicable.
- Known-answer / sanity test: the trace must locate the layer-wise knapsack value measurement in the code (reading code only, without opening its allocations), confirming the trace can find a scoring expression.

## Metrics
- Primary: count of per-head value screens found (0 or more), each with file, line and one affected option.
- Secondary: manifest availability (found | missing).

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| 0 screens found, manifests present | Current pipeline cannot be affected | C-0142 supported (by this audited trace); C-0141 parked | P for other targets |
| at least 1 screen found with an affected option | A real decision exists | C-0142 refuted; C-0141 proceeds | E-B runs |
| manifests missing | Premise unverified | none | E-B runs, premise marked unverified |

## Budget
- Max GPU-hours: 0 (CPU under 1 hour)
- Max wall-clock: 2 h

## Pseudocode
```
for path in [search_mckp.py, second_search_new.py, baseline_search.py] + run manifests:
    find where a value-cache option is scored or admitted
    record granularity, scoring expression (file:line), one affected option or null
```
