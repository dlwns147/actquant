## K1

- **title:** "Prevention or repair: does recomputing the recurrent state from a host-side KV8 copy beat progressive early precision (PM-KVQ) and host-copy row fetching (SpeCache) when low-bit KV makes long reasoning fail to terminate on a hybrid?"
- **root_question:** "Qwen3.5-4B runs with weights fixed at W4 and KV at 2 bits. When it fails to terminate, is the failure carried by the recurrent state that low-bit attention reads wrote into, so that it can be repaired after the fact, or only prevented by spending more bits early?"
- **contribution:** "If the state carries it: KV2 plus 'shadow replay' wins. Shadow replay periodically recomputes each request's recurrent state, and the rows written since the last refresh, from a host-side KV8 copy. It costs no extra GPU peak memory and about one extra prefill pass of compute. It would beat PM-KVQ and SpeCache on correct answers at equal measured peak. That would move long-decode KV methods on hybrids away from per-token precision schedules and toward state hygiene. Serving systems with host copies (SpeCache, ElasticKV) would spend PCIe and host bytes on state refresh, not row fetches. If the state does not carry it: repair at fixed peak is bounded at the cut, and prevention (early precision) is the only lever. That makes it the right comparator class for E-0102-style row promotion."
- **source_type:** "bridge (our observation x a paper's account)"
- **source:**
  - **E-0097:** a tie at 71.8 / 72.2 / 70.2 with capped<->correct swaps, and the loss is termination. Removing it drops the termination endpoint and the reason to look beyond per-layer allocation.
  - **E-0078:** progressive beats static KV2 by +10.8 [3.3, 18.3] at the same KV peak. This shows time policies separate at equal peak, which the contest needs. Removing it leaves no evidence that the contest is separable.
  - **E-0069/E-0070:** state error and attention KV exchange error in hybrids; a layer-0 state error tail is carried 66–80% by KV rows. That is the reverse direction, and it is the only internal evidence that the two memories couple. Removing it leaves the transport hypothesis with no internal prior; the test is unchanged.
  - **arXiv:2611.38968:** claims 'KV errors are committed once'. This is the rival and predicts the state contrast is 0. Removing it leaves the state arm with no published rival.
  - **arXiv:2505.18610 PM-KVQ:** the prevention comparator. Removing it removes the strongest long-decode comparator.
  - **arXiv:2503.16163 SpeCache:** low-bit GPU copy plus a full host copy, fetching important 16-bit entries each step. This is the strongest row-repair comparator using the same host resource. Removing it leaves 'it wins only because it has a host copy' unaddressed.
  - **arXiv:2612.11997:** dropped as decoration. It is weights-only, and its same-prefix continuation does not change any arm.
- **first_pass:** "Stage-2 K1, repaired. The question changes from 'text, rows or state' to prevention versus repair at matched peak. The mechanism step is kept as a gate with identical future writes."
- **thesis:** "new: whether KV-read error persists through the recurrent state of a hybrid during long generation. This decides whether dynamic KV methods should allocate precision over time (prevention) or periodically recompute the state (repair)."
- **hypothesis:**
  - **Mechanism (transport):** each 2-bit read perturbs the attention output, and the next GDN layers write that perturbation into their states. In slow-decay heads it persists for about 1/(1−α) steps. E-0074 ties slow heads to reasoning loss, and a weight-only time constant ranks the heads. Accumulated slow-head drift lowers the chance of closing the thinking block.
  - **Same-prefix prediction (identical KV2 future writes):** recomputing only the state from KV8 reads recovers termination on at least 25 percentage points (pp) more branchable units than the replay-numerics control. Recomputing old rows as well adds less than 10 pp.
  - **Method prediction:** shadow replay works like this. At every refresh point (fixed a priori at T = 2K tokens, the chunk granularity, not searched), the generated tokens since the last clean checkpoint are re-run. Attention reads come from the host KV8 copy, chunk by chunk. The run writes a clean state checkpoint, fresh KV2 rows on the GPU and KV8 rows on the host. It beats PM-KVQ and SpeCache by at least 4 points on fresh items at equal measured GPU peak.
  - **Weaker alternative considered:** the text-carried mechanism implies spending bits early in generation. Its method is a schedule that progressive/PM-KVQ already implements, and it tied in E-0097. It adds no new method, so it serves only as the comparator.
- **rival:**
  - **Committed-once / text-carried (2611.38968; PM-KVQ's premise):** the state contrast is 0 within the control's noise. Any gain from shadow replay comes only from its re-written rows, a row effect that SpeCache already buys with the same host bytes. So shadow replay is no better than SpeCache and no better than PM-KVQ.
  - **Simplest account (the extra resource):** shadow replay wins only because it has a host copy. It predicts the same gain for SpeCache at equal host bytes and PCIe traffic.
- **estimand:** "Primary (gate): on branchable units with identical prefix, numerics, convolution cache and KV2 future writes, the termination recovery from replacing the state alone, (a2)−(f). Secondary: the incremental row effect (b)−(a2). Contest: paired accuracy of shadow replay minus the best of {PM-KVQ, SpeCache} on fresh items at equal measured GPU peak, with throughput reported."
- **poc:**
  - **Step 0 (CPU feasibility, about 0 GPU-h):** count branchable units in the stored E-0097/E-0098 A0 and KV2 traces, for t ∈ {2K, 4K} fixed before any onset is looked at. A unit is branchable if A0 finishes correct, KV2 caps, both traces are longer than t+256 tokens, and KV2 has no repeated 64-gram before t. Loop onset is only a covariate; onset-based cuts are dropped.
    - Pass: at least 80 units at one t. If fewer, screen fresh MATH L3-5 at the measured branchable rate until 80.
  - **Step 1 (mechanism, about 8–10 GPU-h):** Qwen3.5-4B, W4 awqclipstd, FP32 state, KIVI+Hadamard KV2, greedy, 32K cap. Every branch continues with KV2 writes. The branches:
    - (a) inherited state and rows;
    - (f) replay control: the same chunked replay path, reading KV2 rows;
    - (a2) state recomputed by replay with host-KV8 reads, original rows kept;
    - (b) state and rows recomputed by that replay, rows re-quantized to KV2.
    - Reported separately, not in WIN: (a') inherited state and rows with BF16 future writes, for the future-write effect.
    - Scorer: production MATH grader plus cap flag. Paired; at n = 80 the SE of a paired share difference is at most about 0.075.
  - **Step 2 (contest, about 30–35 GPU-h, run only if Step 1 passes):** 400 fresh MATH L3-5 items, 32K, B = 16. Arms at an equal measured GPU peak, counting sink/ring buffers per E-0094 and replay workspace:
    - static KV2;
    - PM-KVQ from the released code, first checked to reproduce E-0078's gain over static;
    - SpeCache-style low-bit GPU copy plus host KV8, with per-step top-k 16-bit fetch at the same host bytes and PCIe volume as shadow replay;
    - KV2 plus shadow replay;
    - A0 as reference.
    - Endpoints: accuracy, cap rate, tokens/s including replay. Total about 45 GPU-h, under the 64 cap.
- **win_kill:**
  - **Gate:** (a2)−(f) ≥ 0.25. Basis: more than 3 SE at n = 80, and E-0097's capped<->correct swap scale. If it passes, transport is real, and Step 2 runs. If (a2)−(f) ≤ 0.10, the committed-once account stands; drop shadow replay. Report (b)−(a2) as the ceiling on any row-repair policy (E-0102-style) at the cut. If it is also ≤ 0.10, repair at the cut is bounded and prevention is the only lever. Between 0.10 and 0.25: undecided; no contest.
  - **Contest WIN:** shadow replay minus max(PM-KVQ, SpeCache) has a paired 95% lower bound > 0 at 400 items. E-0097's interval half-width is about 3.75, so a gain of about 4+ points is needed. Throughput loss versus PM-KVQ must be at most 25%; the basis is one extra prefill pass of generated tokens, with prefill per-token cost at most about a fifth of decode at B = 16. To be confirmed by Step 2's measurement.
  - **Contest KILL:** shadow replay ≤ SpeCache. Then the host copy is worth more as row fetches, even with transport real.
- **Counterexample check:**
  - *The rival is true but the gate fires because chunked replay numerics knock runs out of loops.* The (f) control uses the identical replay path, so this cannot satisfy the gate.
  - *The rival is true but the contest fires because of the extra host resource.* SpeCache gets equal host bytes and PCIe traffic.
  - *The rival is true but the contest fires because of the re-written rows.* The row share is measured in (b)−(a2), and SpeCache covers row repair.
  - *PM-KVQ underperforms through a weak port.* The reproduction check against E-0078 blocks this.
  - *Future-write precision drives the effect.* All WIN contrasts hold future writes at KV2.

```repair
repair:
- {id: "K1", answers: ["future-write precision can satisfy State WIN with zero state effect -> every gate contrast continues with KV2 writes; the state contrast is (a2)-(f) on the same replay path; BF16-future-write effect reported separately as (a')-(a)", "80-120 eligible units is a projection -> Step 0 counts branchable units on stored E-0097/E-0098 traces before any GPU run, with a pass rule of 80 and a measured-rate fallback", "eligibility admits capped traces with no repeated 64-gram and A0 traces already ended before the cut -> fixed t in {2K,4K} set before onset is examined; both traces must be open at t+256; onset-based cuts dropped; units with a repeated 64-gram before t excluded", "primary question should be prevention vs repair at fixed W4 on correct answers at matched measured peak, with replay cost -> Step 2 contest of shadow replay vs PM-KVQ (prevention) and SpeCache (row repair with the same host copy) at equal measured GPU peak including sink/ring and replay workspace, reporting tokens/s with replay", "use (a2)-(a) for state and (b)-(a2) for the incremental old-row effect -> both reported, with the (f) replay-numerics control as the primary baseline", "G-0171 requires a per-allocation termination predictor or a separable tier -> this is not a per-layer allocator; it contests time policies already shown to separate at equal peak (E-0078 +10.8 [3.3,18.3])", "E-0102 recent-KV promotion is the closest internal intervention -> (b)-(a2) bounds any row-promotion repair at the cut; shadow replay acts on the state proactively, not on rows at loop onset", "strawman rival -> rivals are now 2611.38968's committed-once account (state contrast 0) and the extra-resource account (SpeCache at equal host bytes matches it)"], changed: "Mechanism: KV-read error persists in slow-decay GDN state. Method: shadow replay, a periodic state and recent-row recomputation from a host KV8 copy at zero extra GPU peak memory. Test: a gated two-step design (same-prefix mechanism with identical future writes, then a fresh-item contest against PM-KVQ and SpeCache at equal measured peak). Onset-based cuts and the text/rows/state three-way WIN are removed.", dropped: ""}
```

```searches
searches:
- {query: "hybrid linear attention recurrent state recompute refresh from offloaded KV host memory during decoding low-bit KV 2026", where: "web/arXiv", hits: ["arXiv:2608.30386 DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", "arXiv:2605.19049 KVBuffer: IO-aware Serving for Linear Attention", "arXiv:2604.18529 HybridGen"], open: "no method recomputes the recurrent state from an offloaded higher-precision KV copy to undo low-bit-read contamination; DASC stores or recomputes boundary states only for prefix reuse"}
- {query: "low-bit KV cache full-precision CPU offload copy upgrade pages during decoding reasoning accuracy ShadowKV quantized GPU cache 2026", where: "web/arXiv", hits: ["arXiv:2503.16163 SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs", "arXiv:2611.38220 TesseraKV: KV Paging via Co-retrieval", "arXiv:2512.19206 MixKVQ", "arXiv:2511.11907 KVSwap"], open: "SpeCache-type row fetch is untested on long-reasoning termination and on hybrids; no comparison with state recomputation"}
refs:
- {id: "arXiv:2503.16163", title: "SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs", url: "https://arxiv.org/html/2503.16163v1", checked: "2026-12-12"}
- {id: "arXiv:2608.30386", title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", url: "https://arxiv.org/pdf/2608.30386", checked: "2026-12-12"}
- {id: "arXiv:2605.19049", title: "KVBuffer: IO-aware Serving for Linear Attention", url: "https://arxiv.org/pdf/2605.19049", checked: "2026-12-12"}
papers:
- {id: "arXiv:2503.16163", title: "SpeCache: Speculative Key-Value Caching for Efficient Generation of LLMs", date: "2025-03", result: "full KV in CPU memory, low-bit copy in VRAM; per-step fetch of important 16-bit entries chosen by the low-bit copy, prefetch overlapped with decode", assumption: "importance under the low-bit copy identifies the entries whose precision matters", endpoint: "long-context task accuracy and throughput", open: "long-reasoning termination; hybrids; whether row fetches can undo error already written into recurrent state", contradicts: ""}
- {id: "arXiv:2608.30386", title: "DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving", date: "2026-08", result: "1.32-2.22x checkpoint compression, 16.1-42.0% lower mean TTFT for hybrid prefix reuse", assumption: "boundary recurrent state is stored or recomputed for prefix reuse; full-attention KV unchanged", endpoint: "checkpoint bytes, TTFT", open: "state recomputation as error repair during decoding", contradicts: ""}
```

**Not verified:**
- **SpeCache:** its reasoning-task results and exact fetch budget; I only saw the search summary.
- **E-0102:** design and status, known only from the gate's quote.
- **Branchable-unit count:** whether the stored E-0097/E-0098 traces include per-token outputs; Step 0 depends on this.
- **Shadow-replay cost:** the ≤25% throughput-loss basis is an estimate until Step 2 measures it.
