# Research Charter — actquant: search metrics / search methods for joint W + KV + pruning allocation

> The only document a human must write. Every agent follows it with the highest priority.
> Adapted 2026-12-02 from the PI's standing goal and the project record (`context/`). Changes are recorded in `process/CHANGELOG.md`.

## 1. Goal
### 1.1 Main goal
(G-31, 2026-12-11) Weights are fixed first at the best available quantizer (our AWQ W4, awqclipstd on Qwen3.5; the AWQ table on dense), as a deployment does; given those weights, find novel, theory-grounded methods that allocate the runtime memory that grows with batch x length: (a) dynamic KV allocation / quantization (per layer, per head, per token or over generation time) and (b) joint KV + recurrent-state optimization on hybrid linear-attention + full-attention models. Success = better long-generation benchmark results than the strongest published KV / state methods at equal measured runtime memory (§7). W / KV joint allocation is no longer the target (earlier verdicts E-0085..E-0094 stay as record).
**Deliverable components** (kit 616e7e0; status and evidence in RESEARCH.md Now):
- **D1 AS SET BY THE USER 2026-12-24** ("정해진 메모리에서 토큰수가 점차 늘어나니까 state / kv cache 를 동적으로 최적으로 줄이는 형태로 할당 으로 목표를 설정하자 그냥"): at a FIXED runtime memory, as the
  token count grows during generation, shrink the recurrent state and the KV cache dynamically and optimally. Acceptance (PI reading): at equal measured PEAK memory, better long-output accuracy (MATH, ZebraLogic) than
  the best static plan that fits at the last token AND than progressive KV alone (PM-KVQ style) with a fixed state. Named baseline (user 2026-12-24): PM-KVQ, https://arxiv.org/pdf/2505.18610 (settings, our port and its gaps: knowledge/literature/2505.18610.md). Second named baseline (user 2026-12-24): BreadthKV, https://arxiv.org/pdf/2610.05685 (few bits, more tokens, eviction; knowledge/literature/2610.05685.md). This replaces the static joint plan as the target and the order "state first, KV second" (G-80, G-81) below; the rest of D1 below holds where it does not conflict.
- CONTRIBUTIONS AIMED AT, set by the user 2026-12-30 ("일단 우리가 예상, 목표하는 기여는 1. kv, state dynamic optimal mixed precision 을 위한 효과적, 효율적인 score 및 탐색 방법 2. state dynamic optimal mixed precision 을 위한 효과적인 양자화 방법 3.  다른 연구와 구별되는 우리 목표에 대한 기타 중요한 점 정도로 보니까 이걸 목표해서 진행"): (1) score + search for the dynamic KV + state allocation, effective and efficient; (2) a quantization method for the state under dynamic mixed precision; (3) other points particular to this goal. GENERALITY, set by the user 2026-12-31 ("다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해 하이브리드 모델들에 일반적으로 통용되는 방법을 제안하는기 목표임"): the method is to hold for hybrid models in general; small models of other hybrid architectures are tested.
- D1 (G-31 b): a joint KV + recurrent-state allocation method for the hybrid (Qwen3.5-4B, W4 fixed) — acceptance: paired win in accuracy at
  equal measured runtime memory over the best static KV x state cell and the strongest published KV / state methods (KIVI g128, GGA+PW,
  PM-KVQ) on the Suite v1 long-output bench, no loss on long input (long input deferred by G-99; whether the no-loss condition stays: PI reading, asked 12-20) — missing: the method (the E-0108 grid shows the best cell changes with
  output length: K3S5 below 8K, R at 8-16K) and its test — in progress.
  (G-32, 2026-12-16) D1 also asks for a mathematical model of mixed-precision state (and KV) quantization cost:
  derived, reviewed as a proof, with measurements for its assumptions and for the predictive assessment of every model it
  proposes (scored against a simple strong rival before it is relied on or credited; G-85) — `deliverable: math` for that part
  (confirmed by the user 2026-12-17, G-46; derivation process/derivations/cak1).
  (G-80, 2026-12-18) Short term: a state mixed-precision model and, separately, a KV mixed-precision model, each better
  than the latest best published modeling on its own axis (state: GGA+PW / PACE / STEP; KV: KIVI / PM-KVQ / KVmix /
  MultiAlloc / HqeKV); the joint split comes after. (G-81) The short-term target is the STATE model first; KV second.
  (G-90, 2026-12-18) The modelling may come from any applicable research field, not only from quantization work.
  (G-97, 2026-12-19) The storage method (codec) itself may be changed so that less error builds up at the same bits: "같은 비트에서 오차가 덜 쌓이도록 저장 방식
  자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨". Condition: hardware-friendly. Same measured bytes; every codec change reports its added operations and measured tok/s next to the unchanged codec.
- D2 (G-31 a): dynamic KV allocation / quantization on a dense model — acceptance: same rule on dense — missing: everything — open (paused by
  D-089 scope).
- D3 (D-087): a packed engine that measures the runtime memory of every D1 arm at serving throughput — acceptance: codec oracle pass and
  >= 6,000 generated tok/s per RTX PRO 6000 for every joint arm (the number is a PI reading of D-087 "vllm급 처리량", asked 12-20) — missing: state arms at 3.5-3.8K (engine98u) — in progress.

**Component structure** (DRAFT, kit c1fee59; PI reading, asked 12-20): D1 parts: (a) KV cache, decision unit = layer x {K, V} width (KIVI g128); (b) recurrent state, decision unit = head group (96 groups of 8 heads) width (GGA+PW codec). Shared: runtime memory budget, stated as measured peak MB. Measure per part: KV - none validated yet (no matched KV-score test; E-0128 p33 step 4); state - gradient (Eq. 8) costs beat chunked JSD costs in accuracy at equal bytes while chunked JSD ranks the plans the other way (p27, p29), cause open (p33, p34, 2x2 score x corpus). Conversion to one objective: open - raw costs differ in scale (KV summed over T vs state per snapshot; p28 collapse); any conversion is checked by accuracy at equal measured memory. Interactions: the split acts mainly through state bytes (cliff ~7 MB); KV layout at fixed state is neutral (p22). Designs choose KV and state jointly and attribute one part with the other matched (prereg `Contrast:`).

### 1.2 Areas
- Hybrid (T-4, first): W {2,3,4} b and attention-layer KV {2,3,4} b like the Transformer menu; recurrent-state width left to evidence, sub-4-bit state studied (G-8, G-9, G-10, G-18). Development model Qwen3.5-2B, verdicts on Qwen3.5-4B (G-6). Baselines are the strongest published hybrid / SSM quantization and allocation methods, not knapsack / grid (G-6). Per-component standard quantizers follow the literature (G-8, G-13); weights use a calibrated quantizer (AWQ/GPTQ; W2 via AWQ asym + clipping or AutoRound), RTN only as a reference (G-12, G-19, G-20). Analytic state-error model as an allocation metric (G-17); memory model over W / KV / state by seqlen and batch (G-11, G-14); progressive KV on a hybrid (G-16).
- Dense W+KV joint allocation, in parallel with T-4: latest KV-cache research enters as search methods / metrics (G-15, G-16, G-22).
- Transformer: per-benchmark score T-1 first, search methods built on the chosen score afterwards; knapsack and grid are the Transformer baselines (G-5, G-6, G-7).
- Long reasoning (Q-019): primary regime is long input (>= 16K, G-25) and long output, batch as a memory axis (G-23, G-24, G-28); long-input / long-output tasks chosen per G-26, G-27.
### 1.3 How work is chosen
- T-4 and dense W+KV run side by side; freed lanes go to whichever has a gated question first, dense gets at least half until a dense verdict exists (G-15, G-22).
- (G-31) One ordered programme: benchmarks (E-0087 set), then one baseline table of published KV / state methods at fixed W, then method contests for (a) and (b); G-29 / G-30 requests are part of it (Q-044 lifted the old freeze).
- No pivot away from the search-METHOD question (G-2).
### 1.4 Rules the user set for the research
- A score counts when it captures, per benchmark, the mechanism that moves that benchmark's score, not when it fits benchmark data; benchmark-free is not required; fresh judging items stay held out (G-7).
- One procedure, objective and set of global hyperparameters for every model and length (1K-1M); demonstrate on Qwen3-8B and Llama-3.1-8B at 16-128K first (G-1).
- Transformer weights come from the precomputed AWQ table, not rebuilt each run (G-13).
- Memory is the equal-memory unit: byte caps name their (batch, seqlen) regime (G-11, G-28).
- Literature surveys the user asked for live in knowledge/surveys/: 2026-12-10 hybrid KV+state and dynamic KV gap survey -> knowledge/surveys/2026-12-10-hybrid-kv-dynamic-kv-gaps.md (G-29; weights excluded; 3 candidates, 0 adopted).

## 2. Mode
solve
- Search for problems: asked the user 2026-12-23 (inside the goal / adjacent areas / anywhere); NO ANSWER YET, so inside the goal. Replace this line with their words.

## 3. Scope / Non-goals
**In scope**
- New search metrics (benchmark-free no longer required, §2a 2026-12-09: they must reflect each benchmark's own mechanism). Each must be derived from a theory of how quantization error reaches the decisions that benchmarks score.
- New search or selection METHODS over the W / KV / pruning space.
- Diagnostics on existing intact configurations that explain why a baseline wins, with tokens, logits and generated outputs as evidence.
- Prospective selection trials, with picks locked before fresh verdict items are scored.

**Out of scope (must not be proposed)**
- Any J variant as a new metric. J = token-averaged JSD to FP16 on 16 gov_report documents. Excluded variants include other JSD / KL / CE forms, windows, corpora, lengths, token weightings, power and tail means.
- Using the knapsack's configs or allocations in any way, including:
  - seeding from them;
  - hybrids and part swaps;
  - configs matched to their allocation;
  - priors derived from them;
  - "why" ablations built from them.
  The knapsack is an unchanged comparator only.
- Benchmark (verdict) data in calibration, metric design or selection. Verdict items may only JUDGE or serve as a labelled diagnosis. (§2a 2026-12-09: task-format inputs of a benchmark may be used; the items that judge a locked pick stay held out.)
- Additivity / decomposition / rate-distortion / Lagrangian analyses of the loss.
- Racing, successive elimination or partial-document scoring of candidates.
- Heuristic, easy or incremental ideas: hand-tuned constants, bins, margins, model-specific fixes.
- (Proposal rule, PROCESS.md) Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the field believes or does. A method is not a tweak when its design follows from an established mechanism or a published failure and it is tested against the strongest existing method at matched cost.

**Contributions:** both — new search METHODS and new search METRICS (§1), each derived from a stated mechanism and tested against knapsack and grid at matched memory; diagnostics count only when they state which metric or method their answer changes.

## 2a. Directions the user added
Moved: every user research direction is folded into section 1 and kept verbatim, dated, in process/goal_sources.md (G-ids).

## 2b. Weak for this project
<!-- proposed by the PI on 12-07 from the engine-era records; the user confirms or edits (decisions Q-002) -->
- Another fidelity-to-FP16 reading of prose (about 100 attempts, G-0001..; every one ranks the knapsack below s0le at 5.155 / 5.762).
- A selector over the existing verdict-scored pool (its oracle already loses by 1.01 / 0.92, C-0003).
- A verdict diagnostic with no search metric or method downstream (T14 / E-0027: floor and parser effects, no decision changed).
- An accounting audit of past runs that cannot change a future allocation (C-0142: no past run applied the screen).
- Coverage / diversity variants of the stage-2 proposal step without a model of why productive proposals cluster (E-0034, E-0041).
- Repeats of graveyard items (`knowledge/graveyard.jsonl`, `context/LEDGER.md`) without a met `revive_if`.

## 3b. Evaluation suite (versioned: Suite v1, 2026-12-13; user directives D-066..D-088)
- Decision: hybrid joint KV + recurrent-state allocation by length (G-31). Model Qwen3.5-4B (verdicts), weights W4 AWQ awqclipstd
  (fixed), thinking chat template, sampler = model's recommended (temperature / top-p / top-k), per-item seed SEED_BASE + idx.
- Long output: MATH test (EleutherAI/hendrycks_math), items short200 (Level 1-2, seed 100121) + e90 (E-0090) + new200 (E-0097),
  generation cap 16,384 tokens (D-086), scorer finalize87 (boxed answer, capped = 0); bins by own / fp output length <4K, 4-8K, 8-16K, cap.
- Long input (DEFERRED 12-20, G-99: no scoring until the user lifts it; long output only): RULER-hard (multikey NIAH-3, variable tracking, cwe, qa_2) at 8K / 16K / 32K, 50 generated instances per task and length,
  string-match scorer (E-0106 run106 / tasks99); bins = input length.
- Arms (joint grid, KV g128 = KIVI K per channel / V per token, groups of 128, Hadamard, recent tokens bf16 until the group completes):
  KV {4, 3, 2} x state {fp32, GGA+PW 5.78 b}; A0 = bf16 KV + fp32 state reference.
- Memory unit: bytes per sequence = KV payload + g128 scales / zeros + bf16 window + state codes + PW queue, at the item's length.
- Runtime: research iterations on stock vLLM 0.35 with fake quantization of KV and state at the packed codec's exact values (D-088);
  measured-runtime-memory claims on the packed engine (engine98t / engine98k). Baselines: strongest published (frontier.md), their
  released code where it exists.

## 4. Baseline (S0 calibration target)
- Baselines: knapsack (MCKP on per-layer FP16-referenced sensitivities) and grid, plus our J search pick `s0le`.
  - Model: Qwen3-8B, 16K.
  - Budgets: 4.548, 4.750, 4.953, 5.155, 5.357, 5.560, 5.762, 5.964, 6.166, 6.368 GiB.
- Verdict:
  - HELMET-200: json_kv, 4 KILT RAG, msmarco rerank, 4 ICL.
  - LongBench-16K (8 tasks).
  - Scored as an 8-family macro, but ALWAYS reported per task and per budget, with generated tokens and logits.
- Measured values, knapsack minus s0le (enlarged verdict, paired 95 % CI):
  - 4.548: −1.31 [−2.62, +0.04]
  - 5.155: +0.87 [+0.11, +1.60]
  - 5.357: −0.74 [−1.40, −0.07]
  - 5.762: +1.06 [+0.38, +1.75]
- Calibration is treated as passed. Every arm's verdict outputs are stored under `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100`, and logit passes under `search/save/logit/`. Re-measurement on L40S reproduced the stored gold log-probs (−6.06 vs −6.10).

## 5. Resources & Constraints
- Cycle: 4 h (wall clock, submission to scored rows; longer studies staged, smallest decisive slice first)
- Compute: SLURM.
  - Probes: L40S, QOS normal. The actquant docker image does NOT run on RTXPro6000.
  - Benchmarks: A100-80GB or H200, QOS add_hpgpu. Same GPU type within any comparison.
  - The queues are congested (hundreds pending), so expect hours of waiting.
- GPUs are plentiful (PI, 12-03): many Slurm GPUs may be used at once.
- Max GPU-hours per single experiment: 64. Anything larger needs PI approval (blocking escalation).
- Breadth is expected: run several independent hypotheses / PoCs in parallel threads (`split`), each with its own minimal PoC, instead of one serial chain. A pending diagnostic never blocks GPU PoCs of other threads.
- Code and data: `/login2-data/leesangjun/SJ/actquant/search`.
  - Probes: `tests/*.py`.
  - Judges: `tests/analysis/*.py`.
  - Archive: `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats` (10,520 configs with J).
  - Verdict outputs: as in §4.
  - Configs: `archs.csv` per arm directory.
- Running a GPU job:
  - Wrap the command in the docker job script: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/<probe>.py ..."`.
  - Submit it with sbatch as in `process/site_notes.md` (job name `aqrl_*`, START / EXIT log stamps, a jobs.jsonl line per run). It runs inside the search directory in the container. (12-07: the engine and `python -m rloop job` are gone.)
  - CPU analysis: `sbatch -p cpu-max10 -q nogpu --job-name=aqrl_<name> ... sbatch/actquant/cpu_job.sh python3 -u <script>`. Never heavy work on the login node. Every Slurm job of this project is named `aqrl_*`.
  - Raw arrays and other result files above ~50 MB go to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/<E-id>/` with a pointer file in `results/`; experiment folders are copied into every model call.
- Every new probe gets a one-item smoke job (results/smoke/) before the full run, wrapped like every job. (12-04: E-0023's prose one-item line failed with rc 127.)
- Smoke-test every new probe on ONE item before submitting. Two jobs were lost on 12-02 to an OOM and a missing no_grad.

## 6. What I already know (tacit knowledge)
Full record: `context/LEDGER.md` (every attempt with outcome), `context/PROJECT_recent.md` (12-01 / 12-02 entries) and `context/codex_rounds/` (R6-R18 sealed proposals and reviews). The essentials:
- **About 100 metric attempts failed.**
  - J was reweighted about 70 ways.
  - About 30 other readings were tried: tangent, oracle probes, structural, attention-error, spectral S, trace TR, margin erosion, branch-intervention D, crossed-context M, retokenization, self-noise NL.
  - Every fidelity-to-FP16 reading on prose ranks the knapsack BELOW s0le at 5.155 / 5.762. The knapsack wins there anyway.
- **Feasibility.** On the five knapsack-independent arms with verdicts, even a benchmark oracle loses to the knapsack by 1.01 / 0.92 at 5.155 / 5.762. No selector over the existing pool can win there. Whether ANY admissible config beats the knapsack has never been tested: no metric-free uniform sample was ever verdict-scored.
- **The panel is over-used.** The 40-config panel has judged about 30 metrics, so it is fit only to reject. Adoption needs a prospective trial.
- **Failures are task-specific output events:**
  - json_kv suffix copy errors;
  - qasper bare "unanswerable" (knapsack 60 / 178);
  - TREC valid-but-wrong labels at equal length;
  - code restarts.
- **At 4.548 the macro hides a trade:** knapsack json_kv +19, qasper −10, code −5.
- **ICL at 5.762:** first-token top-1 is 1.000 for both arms, yet 38 vs 5 items are uniquely correct. The decision lies in answer IDENTITY.
- **R17 interim (renaming test).** Errors under label renaming are almost all same-CLASS (decision errors), not same-name.
  - On TREC coarse the knapsack beats FP16 itself (0.789 vs 0.680). On TREC fine and Banking77 it only matches FP16.
- **Search traces.** 162 / 200 stage-2 batches improved no budget. The target-budget picks came late (rounds 149-174).
- **Length.** Llama's lead grows 16K→64K. Qwen3 shows recall losses at 32K. Every historical 128K box pick overspent.

## 7. Success criteria for this charter
A frozen procedure (benchmark-free not required since §2a 2026-12-09) (metric and/or search method), applied identically to every model and length, whose locked picks beat BOTH knapsack and grid. The test:
- fresh knapsack-independent candidate pools;
- fresh verdict items;
- simultaneous positive lower bounds at 5.155 and 5.762 on Qwen3;
- no significant loss at any other budget.

Results are reported per task with tokens and logits. A mechanism supported by an audited experiment, together with a PoC that passes its preregistered criterion, closes the charter's first phase.

## 8. Direction-level kill criteria
- A metric-free uniform sample shows no knapsack-beating config at either target, AND no supported mechanism explains the knapsack's win. The direction then pivots to the search SPACE.

## 9. Human checkpoints
- Blocking:
  - direction KILL / pivot;
  - changes to process gates or budgets;
  - confirming a key positive result;
  - any experiment above 64 GPU-h;
  - benchmark runs on non-A100/H200 GPUs.
- Non-blocking: everything else (`human_timeout_h` 0).

## Changes
- 2026-12-07 · moved from the rloop engine to the template kit (D-001): §3 gets the kit's proposal rule, Contributions and §2b (proposed, Q-002); §5 job submission via sbatch (site_notes.md) instead of `python -m rloop job`; engine-era charter kept at archive/engine/CHARTER_engine.md.
- 2026-12-08 · §3 In scope: linear-attention and hybrid models (D-024, the user's words).
- 2026-12-08 · §2a "Directions the user added" (kit fc5011e): D-007, D-014, D-024 moved here verbatim.
- 2026-12-09 · §1: main research topic = hybrid-model W/KV quantization (user, verbatim; a research topic, not a directive).
- 2026-12-09 · §2a: Transformer side = find an efficient, effective score that reflects each benchmark (user, verbatim); search method follows the score.
- 2026-12-09 · §2a: hybrid baselines = related work (not knapsack / grid); dev model Qwen3.5-2B (user, verbatim).
- 2026-12-09 · §2a, §3, §7: benchmark-free dropped; a score must reflect what drives each benchmark (user, verbatim); judging items stay held out.
- 2026-12-09 · §2a: hybrid: survey per-component quantizers / optimization in recent work first (user, verbatim).
