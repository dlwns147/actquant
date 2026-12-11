**K1 — PARK, class strong.** The decision worth testing is whether a hybrid server should ever lower the precision of a **running recurrent state** to preserve KV pages for another active request. The broader claim of being first to move memory between KV and state during serving is already taken. The proposed five-point win over a static split could also be achieved by a policy that keeps every running state in fp32.

**What the closest work settles.** StateTier already implements an elastic pool shared by running states, checkpoints and KV. Its Appendix B distinguishes the actions precisely. Admission allocates “one fp32 running state.” Under pressure, the engine evicts a checkpoint together with the KV it keeps alive, ranked by expected prefill work saved per byte. That policy preserved accuracy within 0.7 points of fp32 in its six evaluated settings. ElasticKV supplies the other half of the rival. Its scheduler estimates the current batch’s block shortage, ranks eligible KV pairs and demotes enough pairs to reclaim physical blocks. Neither method tests whether sacrificing an active recurrence buys more *correct final answers* than reclaiming the same capacity from KV across the batch. HybridQuant §4.4 prices a fixed pair of precisions at a specified context length. [StateTier §4, §5.2 and Appendix B](https://arxiv.org/html/2612.07603v1) · [ElasticKV §3.3, Algorithm 1](https://arxiv.org/html/2609.33536v1) · [HybridQuant §4.4](https://arxiv.org/html/2611.38968v1)

**Why the current WIN can select the rival.** E-0078 already gained 10.8 accuracy points over static KV2 at the same 16K-cap KV peak by delaying KV demotion with the state codec fixed. That was an exploratory 120-item result with PACE48. E-0096 p4 separately found that enabling PACE48 cost 19 points on the fixed engine path, with the loss accounted for by unfinished thinking. Together they give an exact-state, pressure-driven KV policy a credible route to K1’s five-point WIN. E-0097 tests long-trace scoring inside a KV allocation search. E-0098 is a registered fixed-W baseline table with no recorded verdict. Neither asks which live request should surrender which kind of memory at a shortage. There is no basis for MERGE. [E-0078 and E-0096 observations](process/observations.md) · [E-0097 and E-0098 estimands](experiments/index.md)

**The fact needed before building the allocator** is whether an online decision to demote a running state yields enough additional correct answers over the best available KV-only action at actual shortage events. The proposed 2K-to-16K sign flip cannot establish that fact. Demoting *all* old KV releases more bytes at 16K by construction. A flip can therefore occur with identical future damage at both ages. Conversely, one request’s state can be cheaper to demote than another’s KV even without a flip in the average for either age. A 4K continuation from 16K also leaves the 32K outcome unknown for every trace still thinking at 20K.

The cheapest discriminating measurement uses the existing calibration arrivals and prefix lengths to replay page demand at the proposed pool size. At sampled shortages where both actions can satisfy the allocation, fork the affected requests from the same prefixes. Compare a state demotion with the best eligible KV-page bundle that releases the required usable capacity, including KV belonging to other requests. Score the paired **change in total correct answers** through natural stopping or the 32K cap. Select actions from information available at the event and evaluate on held-out requests. Weight the gain by how often those choices arise. This also checks attainable precision: five points on 400 items means **20 net additional correct answers**. If fewer than 20 distinct item outcomes can change, the target is out of reach even with perfect selection. Repeated continuations of one prefix do not create additional independent requests.

Advance if that measurement resolves a repeatable state-demotion advantage with enough opportunities to support the target. Retire the live-state arm if its attainable gain falls below five points. A subsequent contest must beat the same pressure-aware scheduler with running states locked to fp32, at equal measured peak memory and comparable service rate. Otherwise either KV demotion or preemption and recomputation can explain the deployment choice. A loss would support protecting running states **on this workload** while continuing to allocate KV dynamically.

```gate
gate:
- id: "K1"
  verdict: PARK
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: "Can an online choice to demote live state yield enough correct answers over pressure-aware KV-only reclamation on eligible shortages? Replay calibration arrivals at P and branch only competing actions, matching usable capacity and scoring to stop or 32K. Advance if held-out gain and opportunity frequency support five points; retire the live-state arm if the attainable gain is below five."
  searched: "2026-12-11; hybrid runtime KV/state reallocation under pressure; elastic state pools and checkpoint eviction; mixed-fidelity KV demotion across batched requests; loss per byte and remaining-horizon allocation; internal KV/state, paging, progressive KV and horizon aliases."
  nearest: "StateTier arXiv:2612.07603 §4 Eq. 2 and App. B Alg. 1; ElasticKV arXiv:2609.33536 §3.3 Alg. 1; HybridQuant arXiv:2611.38968 §4.4. C-0159 parked / E-0078 exploratory done; E-0096 running, p4 observed; E-0097 running; E-0098 registered, no verdict."
  shown: "Elastic cross-request KV/state pooling, value-per-byte checkpoint eviction, and shortage-driven KV fidelity reduction already exist. E-0078 gained 10.8 points over static KV2 with state fixed; E-0096 p4 measured a 19-point cost of sustained PACE48."
  open: "At the same measured peak and comparable service rate, does enabling online demotion of active state beat the identical scheduler restricted to KV demotions by at least five accuracy points on 400 Qwen3.5-4B W4 32K MATH items?"
  reason: "The static-only WIN admits a dynamic KV-only winner. The proposed age flip mixes damage with the growing KV bundle size, and the 4K continuation censors the registered endpoint."
  contribution: "A win would establish when a hybrid server should spend running-state precision to preserve another request's KV; a loss bounded below the deployment margin would justify protecting running states on this workload."
```

```searches
searches:
  - query: "hybrid language models dynamic runtime reallocation KV cache recurrent state precision memory pressure batched requests"
    where: "Web and arXiv, 2026-12-11"
    found: ["arXiv:2612.07603", "arXiv:2611.38968"]
    conclusion: "StateTier already reallocates a shared hybrid pool at runtime and keeps one fp32 state per active request."
  - query: "runtime pressure driven mixed precision KV cache serving batched requests adaptive compression"
    where: "Web and arXiv, 2026-12-11"
    found: ["arXiv:2609.33536"]
    conclusion: "ElasticKV is a shortage-driven KV-only rival. Its decision unit is an eligible KV pair."
refs:
  - {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1"}
  - {id: "arXiv:2609.33536", title: "Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving", url: "https://arxiv.org/html/2609.33536v1"}
papers:
  - {id: "arXiv:2612.07603", passage: "Section 4 Eq. 2 and Appendix B Algorithm 1", shown: "Ranks checkpoint-plus-KV units by reuse and saved prefill work per byte, preserves fp32 active state, and reclaims whole pages."}
  - {id: "arXiv:2609.33536", passage: "Section 3.3 Algorithm 1 and Appendix C.7", shown: "Probes scheduler demand, demotes eligible KV pairs to cover a physical shortage, and promotes when capacity permits."}
```