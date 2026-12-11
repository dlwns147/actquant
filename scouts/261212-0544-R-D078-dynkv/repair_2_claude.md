## K1

- **title:** "Does periodic replay that installs a reconstructed recurrent state beat the same replay that only regenerates rows, PM-KVQ and SpeCache on long reasoning with 2-bit KV on a hybrid model?"
- **root_question:** "Qwen3.5-4B runs with weights fixed at W4, KV at 2 bits and a BF16 host copy. Does the error that 2-bit attention reads write into the Gated DeltaNet state persist enough that installing a recomputed state adds correct answers beyond regenerating the cache rows, at equal GPU peak, host format and transfer budget?"
- **contribution:** "If the hypothesis wins, R-state beats R-rows, PM-KVQ and SpeCache on fresh requests. R-state is periodic replay that installs the reconstructed state; R-rows is the identical replay that keeps the old state. That would establish that low-bit KV error persists through recurrent state in a hybrid model. Hybrid serving with host copies (SpeCache-type, ElasticKV) should then spend replay time on state refresh, not more row fetches. Long-decode KV methods (PM-KVQ) would need a state term. If R-state ≈ R-rows, the field's 'committed-once' account holds on generated answers. The host budget is then better spent on row regeneration or fetching, whichever wins here."
- **source_type:** "bridge (our observation x a paper's account)"
- **source:**
  - **E-0097** (four allocations tie; the loss is termination). Removing it drops the termination endpoint and the reason to look outside per-layer allocation.
  - **E-0078** (progressive beats static KV2 by +10.8 [3.3, 18.3] at equal KV peak). Removing it removes the evidence that time policies separate at equal peak, which the contest needs.
  - **E-0069 / E-0070** (state error and KV rows exchange error; the reverse direction). Removing it leaves no internal prior for coupling; the test is unchanged.
  - **arXiv:2611.38968** ('KV errors are committed once'). This is the rival: it predicts R-state = R-rows. Removing it leaves the key contrast without a published rival.
  - **arXiv:2505.18610 PM-KVQ.** The prevention comparator.
  - **arXiv:2503.16163 SpeCache** (a 16-bit host copy and speculative top-k fetches). The fetch comparator. It fixes the host format at BF16. Removing it reopens 'any host copy wins'.
  - **arXiv:2610.13778 ReplaySSM** (checkpoint plus buffered SSM inputs). It is the nearest replay operation. Its buffered inputs are invalid here, because the replayed attention outputs change the Gated DeltaNet (GDN) inputs, so it cannot provide the refresh. Removing it changes nothing in the test; it is cited only to show novelty.
- **first_pass:** "Stage-2 K1, second repair. The selected-trace gate is demoted to a descriptive mechanism measurement with no veto. The fresh-request contest is decisive on its own. A same-replay arm that commits rows but not state is added. The host format is BF16 for every host-using arm."
- **thesis:** "new: does KV-read error persist through recurrent state during long generation in hybrids, and should dynamic KV methods refresh state instead of re-allocating bits?"
- **hypothesis:**
  - **Mechanism (transport):** each 2-bit read perturbs the attention output, and the next GDN layers write that perturbation into their states. Slow-decay heads keep it for about 1/(1−α) steps, and E-0074 ties those heads to reasoning loss. The accumulated drift lowers the probability of closing the thinking block. Regenerated rows cannot remove drift that is already in the state.
  - **Method (shadow replay, R-state):** every T = 2K generated tokens, the policy does one replay. T is fixed a priori at the chunk granularity and not searched. The replay:
    - re-runs those tokens from the last clean state checkpoint;
    - reads attention from the BF16 host copy, chunk by chunk;
    - commits the regenerated rows (KV2 on the GPU, BF16 on the host);
    - installs the reconstructed state, which becomes the new clean checkpoint.
  - **Prediction:** on 400 fresh items, R-state − R-rows ≥ +4 points, and R-state ≥ max(PM-KVQ, SpeCache) + 4. Most of the gain is capped→correct.
  - **Weaker alternative considered:** refresh only the slow heads (ranked by E-0074's weight-only time constant), or fetch only for steps that feed them. It is cheaper, but it is a subset of the same mechanism and adds a selection rule that is not derived from the mechanism. Under transport, drift is the sum of many small per-step errors, so selecting heads or steps cannot remove what full refresh removes. It is kept only as a follow-up.
- **rival:**
  - **Committed-once plus row regeneration (2611.38968; the gate's counterexample):** the whole replay gain comes from regenerated rows, and installing state adds nothing. It predicts R-state − R-rows ≈ 0 (|diff| < 2 points). A one-time rescue on selected traces does not change this prediction.
  - **Extra-resource account:** any use of the BF16 host copy and transfer budget gives the same gain. It predicts SpeCache ≈ R-rows ≈ R-state.
  - **Prevention account (PM-KVQ):** early precision is the lever. It predicts PM-KVQ ≥ every replay arm.
- **estimand:** "Paired accuracy difference R-state − R-rows on 400 fresh items. R-rows uses identical replay points, compute, transfer and committed rows. Secondary: R-state − max(PM-KVQ, SpeCache) at equal measured GPU peak, with tokens/s."
- **poc:**
  - **Setup:** Qwen3.5-4B, W4 awqclipstd, FP32 state, KIVI+Hadamard KV2 on GPU, greedy, think mode, 32K cap, B = 16. 400 fresh MATH L3-5 items, all arms paired.
  - **Matching:** GPU peak is matched by measurement, including the sink/ring buffers (E-0094) and the replay workspace. The host format is BF16 for every host-using arm.
  - **Transfer budget:** SpeCache gets at least the replay's PCIe volume. Its default top-64 fetch per step exceeds what the replay streams: about 2M versus about 0.26M row-reads per layer per 32K trace. So it is not handicapped.
  - **Arms:**
    1. static KV2;
    2. PM-KVQ, released code at equal peak;
    3. SpeCache as implemented here, BF16 host, top-64;
    4. R-ctrl: the same replay path but reading the KV2 rows, committing rows and state. This is a pure numerics/perturbation control.
    5. R-rows;
    6. R-state.
  - **Validity checks before reading the contest:**
    - PM-KVQ − static > 0, consistent with E-0078.
    - SpeCache − static > 0, i.e. it reproduces its own gain over its low-bit base. If not, the SpeCache comparison is void, not won.
    - R-rows and R-state must differ only in state installation, confirmed by a bitwise check that their committed rows match at the first refresh.
  - **Scorer:** production MATH grader plus cap flag. At n = 400, E-0097's paired interval half-width is about 3.75 points.
  - **Cost:**
    - About 36M generated tokens plus about one extra prefill pass per replay arm: about 50 A100 GPU-h, under the 64 cap.
    - Smoke run on one item first, to measure replay tokens/s and peak.
  - **Descriptive side measurement (no veto):** the one-cut, same-prefix state contrast on branchable stored traces, if Step 0 counts at least 80. About 8 GPU-h, reported as mechanism evidence only.
- **win_kill:**
  - **WIN:** R-state − R-rows has a paired 95% lower bound > 0 and is at least +4. R-state − max(PM-KVQ, SpeCache) also has a lower bound > 0. R-state's throughput is at least 0.75× PM-KVQ's; the basis is one extra prefill pass with prefill per-token cost at most about 1/5 of decode at B = 16, measured in the smoke run. Result: state refresh becomes the hybrid long-decode lever, and it is the first evidence on generated answers that KV error persists through state.
  - **KILL (transport):** R-state − R-rows has an upper bound < +2. Committed-once stands. The host budget goes to whichever of R-rows or SpeCache wins, and state refresh is dropped.
  - **KILL (method):** R-state ≤ SpeCache or ≤ PM-KVQ even when transport is real. The mechanism is noted, but the policy loses at these resource limits.
  - **Perturbation flag:** R-ctrl ≥ R-rows − 2 means any replay perturbation rescues loops. Then a row gain is not attributed to row content.
- **Counterexample check:**
  - *The rival is true (rows carry all the gain) but WIN fires.* WIN requires R-state > R-rows with identical replay, compute, transfer and committed rows, which the rival predicts is 0. A one-time rescue on selected traces no longer enters any rule.
  - *The rival is true but the state install acts as a perturbation that breaks loops.* R-rows also perturbs the run (it commits rows), and R-ctrl measures what perturbation alone does.
  - *SpeCache loses because the port to an 8-attention-layer hybrid is weak.* The check that it reproduces its gain over static KV2 voids the comparison instead of awarding a win.
  - *The host resource explains the win.* SpeCache gets the same BF16 host copy and more transfer.
  - *A small one-time rescue vetoes a winning policy.* The side measurement has no veto.

```repair
repair:
- {id: "K1", answers: ["(R1) future-write precision can satisfy State WIN -> no WIN rule uses a future-write contrast; all replay arms continue with KV2 writes; decisive contrast is R-state vs R-rows on identical replay", "(R1) 80-120 eligible units projected; eligibility admits unbranchable traces -> the selected-trace step is descriptive only; the decisive test uses 400 fresh items, all paired", "(R1) primary question should be prevention vs repair at matched peak with replay cost -> fresh-item contest vs PM-KVQ at equal measured GPU peak, with tokens/s including replay and a 0.75x throughput floor", "(R1) G-0171 needs a predictor or separable tier -> not a per-layer allocator; contests time policies shown separable by E-0078; PM-KVQ reproduction check required", "(R1) E-0102 closest internal -> R-rows (row regeneration) is the general form of row repair and sits in the contest", "(R2) one-time state substitution can rescue selected traces while periodic row regeneration carries the whole fresh-item gain -> R-rows arm: same replay points, compute, transfer and committed rows, old state kept; WIN requires R-state - R-rows lower bound > 0 and >= +4 on fresh items", "(R2) a small one-time rescue can veto a winning periodic policy -> the gate is removed; the one-cut measurement is descriptive, with no veto", "(R2) KV8 store cannot give SpeCache its 16-bit entries -> common host format is BF16 for SpeCache, R-ctrl, R-rows and R-state; SpeCache keeps its default top-64 fetch, which exceeds the replay's transfer volume; claim limited to the implementation tested, voided if it does not beat static KV2", "(R2) define a realizable common host format and transfer budget -> BF16 host copy for all host arms; transfer per trace reported; SpeCache given at least the replay's PCIe volume", "(R2) ReplaySSM / DASC already do replay or refresh -> ReplaySSM's buffered inputs are invalid once attention outputs change; DASC refreshes for prefix reuse; neither installs a state rebuilt from higher-precision attention reads during decode"], changed: "The decisive test is now a fresh-request contest with a same-replay R-rows ablation (state installed vs not), an R-ctrl perturbation control and a BF16 common host format. The selected-trace gate is demoted to a descriptive measurement. Slow-head-only refresh was considered and rejected as a subset knob.", dropped: ""}
```

```searches
searches:
- {query: "ReplaySSM arXiv 2610.13778 checkpoint buffered SSM inputs replay", where: "web/arXiv", hits: ["arXiv:2610.13778 ReplaySSM: Cache SSM Inputs, Not State", "arXiv:2611.01426 FlyWheel: Attention Kernels Built for the TPU", "arXiv:2609.33051 SketchSSM: Write to the Full State, Read from a Compact Sketch"], open: "ReplaySSM replays buffered SSM inputs for speed (1.20-1.47x decode in vLLM; 1.85-2.10x speculative) and supports GDN; inputs are taken as fixed, so it cannot repair state contaminated by low-bit attention reads; no accuracy endpoint for long reasoning under KV quantization"}
refs:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/pdf/2610.13778", checked: "2026-12-12"}
- {id: "arXiv:2609.33051", title: "SketchSSM: Write to the Full State, Read from a Compact Sketch", url: "https://arxiv.org/pdf/2609.33051", checked: "2026-12-12"}
papers:
- {id: "arXiv:2610.13778", title: "ReplaySSM: Cache SSM Inputs, Not State", date: "2026-10", result: "state = checkpoint + buffer of recent inputs, flushed every L steps; 1.20-1.47x decode speedup in vLLM at serving batch sizes, 1.85-2.10x speculative throughput on 120B-class models; separate precisions reduce output KL for an NVFP4 checkpoint; Mamba-2 and GDN", assumption: "buffered inputs are final; replay reproduces the same state", endpoint: "decode throughput, output KL", open: "replay with changed (higher-precision) upstream inputs as an error-repair operation; long-reasoning accuracy", contradicts: ""}
```

**Not verified:**
- **ReplaySSM:** I read only the abstract and the speedup summaries, not the PDF. I did not check its Gated DeltaNet buffer semantics.
- **SpeCache:** the top-64 default and its reasoning results are from search summaries.
- **Throughput and cost:** the replay throughput figure and the ~50 GPU-h estimate are unmeasured until the smoke run.
- **Step 0 data:** whether the stored traces support the descriptive one-cut measurement.

Sources:
- [ReplaySSM, arXiv:2610.13778](https://arxiv.org/pdf/2610.13778)
- [Tri Dao blog: ReplaySSM](https://tridao.me/blog/2026/replayssm/)
- [NVIDIA blog: ReplaySSM](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- [FlyWheel, arXiv:2611.01426](https://arxiv.org/pdf/2611.01426)
- [SketchSSM, arXiv:2609.33051](https://arxiv.org/pdf/2609.33051)
