E-0003 (the Qwen3-8B compression-search replay) failed its first reproducibility check. The verified replay of the archived seed matched only 4 of 50 first-round proposals, and the available timings did not establish that three complete searches and their benchmarks would fit within 64 GPU-hours. [OBS:E-0003] **Keep C-0033 (different search seeds select distinct allocations that tie on prose fidelity but differ on benchmarks) hypothesized at both memory targets.** The audit passed for the feasibility result. No run reached the point of selecting a target allocation. [OBS:E-0003]

### What the experiment predicted

At each target, 5.155 and 5.762 GiB, the experiment called for three new seeds to complete 200 rounds of 50 proposals each. For support, the new picks had to differ, each had to move more than 0.3 standardized allocation units from the archived pick, and each had to fall within the fixed-input repeatability band for log-J, the prose-fidelity objective. Their highest and lowest scores on the historical eight-family benchmark panel had to differ by at least 1 macro point. A paired 95% query-bootstrap interval crossing that threshold would qualify the support. [OBS:experiment/prereg.md]

Identical picks across all three seeds would defeat the distinctness prediction. A range below 0.4 macro points among distinct near-ties would defeat the spread prediction on this panel. A confirmed out-of-band prose gap would send the question of objective convergence to hypothesis development. Failed checks, incomplete runs, insufficient distance, or an intermediate range leave the unresolved clauses open. [OBS:experiment/prereg.md]

### What the raw proposals show

I recounted the candidate-level hit flags. A hit means the proposed allocation’s serialized representation was found in the archive. All recorded hit positions fell within the historical first-round batch. The exact-replay baseline was all 50 historical candidates in their original order. [OBS:results_inbox/E-0003/results]

| Seed and run | First-round hits | Hit rate | Historical set and order |
|---|---:|---:|---|
| 0, ledger-recorded replay | 4/50 | 8% | Both failed |
| 0, earlier attempt without a job-ledger entry | 5/50 | 10% | Both failed in the saved output |
| 1, new seed | 8/50 | 16% | Both differed |
| 2, new seed | 5/50 | 10% | Both differed |
| 3, new seed | 0/50 | 0% | Both differed |

Across the three new seeds, round-one reuse averaged **8.7% ± 8.1 percentage points** (sample standard deviation, one batch per seed), or 13 hits in 150 proposals. These batches precede feedback from new evaluations. They cannot estimate reuse across the remaining 199 adaptive rounds or the variation in final picks. The earlier seed-0 output has a log but lacks a measured-job ledger entry, so the verified baseline consists of one run. [OBS:results_inbox/E-0003/results] [INFER]

All six starting-pool lookups returned their stored scores in each saved run. This checks archive retrieval only. The evaluator never independently rescored prose. The three registered known-answer tests were **untested**: zero allocation distance for equivalent serializations, zero benchmark range for identical outputs, and a one-point range after planting a one-point increase. [OBS:E-0003]

### Decision and limitations

| Memory target | Registered outcome |
|---|---|
| 5.155 GiB | Incomplete. No locked picks, allocation distances, prose-repeatability band, benchmark range, or paired interval exist. [OBS:E-0003] |
| 5.762 GiB | Incomplete. The same trajectory stop left every target-specific outcome unmeasured. [OBS:E-0003] |

The verified seed-0 replay had 46 proposals without a matching serialized key anywhere in the archive. Duplicate keys could obscure which historical row supplied a hit, but cannot explain those 46 absent keys. Equivalent effective allocations encoded differently remain possible because the canonical-identity test was skipped. Hardware, software, or random-state differences are also plausible explanations for the replay mismatch. The experiment did not isolate any one cause. The second archived round and both final archived picks were never verified. An A100 two-round submission has no recorded result and its execution status is unknown. [OBS:E-0003] [INFER]

The implementation keyed the cache by allocation alone, omitting scoring provenance, and returned a missing value on a cache miss. No reported run used those missing values to advance to another round. The cost analysis lacked measured miss times and a priced reserve for benchmarks and repeat scoring. Under its assumptions, search alone required roughly 53–72% reuse to fit the 64 GPU-hour cap. The calculation may double-count proposal overhead because its miss-cost proxy already includes historical search overhead. The registered affordability stop was warranted; the actual full-run cost remains unknown. [OBS:E-0003] [INFER]

The revised execution report agrees with the candidate recount and the incomplete-outcome decision. Its estimate of about 0.1 GPU-hours for a two-round diagnostic that evaluates misses is unsupported by the timings. The earlier execution summary’s claims that sanity checks passed and usage was zero also conflict with the saved replay and job records. [OBS:E-0003]

### Ledger and next stage

- **C-0033 remains `hypothesized`.** Attach `{"type":"experiment","ref":"E-0003"}` to document the feasibility stop. Neither target supplied evidence about seed-dependent benchmark performance. [OBS:E-0003]
- **Propose C-0064 (limited first-round archive reuse) as `observation`, status `observed`.** In a Qwen3-8B compression-search replay on L40S hardware, the ledger-recorded archived-seed run found exact serialized archive matches for 4 of 50 first-round proposals. New seeds 1, 2, and 3 found 8, 5, and 0 matches respectively, each in 50 proposals. Evidence is `{"type":"experiment","ref":"E-0003"}`. [OBS:E-0003]
- **Return to S1 for a replay diagnostic.** The cheapest next check is to compare the archived and replay proposal code, candidate encoding, random-state initialization, and recorded environment before scheduling another search. Recovering exact first-round proposals would resolve one prerequisite. A budget decision would still require measured miss costs and a priced benchmark reserve. No queued experiment belongs to this thread, so no cancellation is proposed. [OBS:E-0003] [OBS:STATE.yaml] [INFER]