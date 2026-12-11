# Research Charter — actquant: search metrics / search methods for joint W + KV + pruning allocation

> The only document a human must write. Every agent follows it with the highest priority.
> Adapted 2026-12-02 from the PI's standing goal and the project record (`context/`). Changes are recorded in `process/CHANGELOG.md`.

## 1. Goal
Find, suggest and test novel solutions or methods, with a theoretical or mathematical approach, that beat grid search and knapsack search for mixed-precision allocation of a long-context LLM. Two kinds count:
- efficient and effective **search methods**;
- **search metrics**, excluding J variants.

**Main research topic (user, 2026-12-09, verbatim: "일단 제일 관심있게 보는 건 hybrid model 의 W/KV quantization 임"): W / KV quantization of hybrid (linear-attention + full-attention) models** — thesis T-4 first; Transformer work continues behind it.

The search space has at least three axes: per-linear weight bits, per-layer K/V cache bits and group sizes, and ThinK pruning. Success means better benchmark results than both baselines at equal memory.

## 2. Mode
solve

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
- (Proposal rule, PROCESS.md) Never propose easy, heuristic, incremental or superficial ideas: a knob, threshold, prompt or pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the field believes or does. A method is not a tweak when its design follows from an established mechanism or a published failure and it is tested against the strongest existing method at matched cost.

**Contributions:** both — new search METHODS and new search METRICS (§1), each derived from a stated mechanism and tested against knapsack and grid at matched memory; diagnostics count only when they state which metric or method their answer changes.

## 2a. Directions the user added
<!-- verbatim, dated; acted on via theses / scout areas / Queue (PROCESS.md step 1). Moved from process/directives.md 12-08 (kit fc5011e). -->
- D-007 · 2026-11-20 · all · "One procedure, objective and set of global hyperparameters for every model and length (1K-1M); demonstrate on Qwen3-8B and Llama-3.1-8B at 16-128K before other models."
- D-014 · 2026-12-04 · all · "NO pivot now (E-0022: 0 of 40 band-uniform draws reach the knapsack). The question is a search METHOD question, not a space question. A pivot stays a blocking human decision and is not to be raised again on this evidence alone. E-0022's raw outputs are the reusable pool."
- D-024 · 2026-12-08 · all · "추가로 linear attention, hybrid 모델의 W/KV quantization 도 진행해"
  - D-024 acted on: thesis T-4, scout batch 3 areas, E-0047 / E-0049.
  - D-007 acted on: T-3 (length transfer) and the 16K-128K checks.

- 2026-12-09 · Transformer · "tf쪽은 각 벤치마크 성능을 잘 반영하는 efficient effective score 를 찾는게 중요하지 않나? 탐색 방법은 그걸 기반으로 맞춰도 되고"
  - acted on: on Transformers the search METRIC comes first (thesis T-1 leads; a score judged per benchmark: rank agreement with each task's results, and its cost per configuration); search methods are built on the chosen score afterwards.

- 2026-12-09 · hybrid · "2b 로하고 hybrid 는 기준선을 knapsack grid 말고 관련 연구 부터 찾아서 제안, knapsack grid는 tf쪽 기준선임"
  - acted on: hybrid development model = Qwen3.5-2B (verdicts on Qwen3.5-4B); hybrid baselines are the strongest published hybrid / SSM quantization and allocation methods, found by a literature search and proposed to the user; knapsack and grid stay the Transformer baselines only.

- 2026-12-09 · Transformer · "benchmark free 여부는 크게 상관 없고 어쨋든 benchmark 마다의 특성 (데이터 같은 걸 말하는게 아니라 실제로 무었때문에 성능이 오르는지)를 반영할수 있기만 하면 됨"
  - acted on: benchmark-free is no longer required. A score counts when it captures, per benchmark, the mechanism that actually moves that benchmark's score (what makes accuracy rise or fall: e.g. copy fidelity of records, class-decision shifts, abstention, length / termination), not when it fits benchmark data. Task-format inputs may be used; the fresh items that judge a locked pick stay held out (validity, not a scope rule). Score quality is read per benchmark.

- 2026-12-09 · hybrid · "hybrid 는 일단 w kv state 각 quant 나 optimization 을 뭘쓸지부터 조사해야 하지 않나 최신 연구에서는 뭘쓰는지를 보고"
  - acted on: before any hybrid allocation work, a survey of what the latest work uses per component (weight quantizer / KV quantizer of the attention layers / recurrent-state quantizer, plus their calibration or optimization: rotation, smoothing, GPTQ-style, learned scales, mixed precision) decides the per-component quantizers of our hybrid stack; reader scouts/261208-2245-hybrid-components.

- 2026-12-09 · hybrid · "t-4 비트 분배를 어느정도로 생각하지? 이건 기존 연구들 확인해봐야 하는데 일단 내가 기존 transformer 쪽에서 하듯이 2 3 4 비트 로 고려하는데"
  - acted on: the hybrid allocation menu starts from the Transformer one, {2, 3, 4} bits for weights and for the attention-layer KV; the recurrent-state menu is checked against the literature first (published state quantizers work at 4 / 6 / 8 bits, below 4 is untested) and proposed to the user (pending answer).

- 2026-12-09 · hybrid · "state 저비튿 ㅗ더 찾아봐" (= state 저비트도 더 찾아봐)
  - acted on: a literature reader on sub-4-bit (1-3 bit) recurrent-state quantization of linear-attention / SSM / hybrid models (what exists, at which bits, with which fixes, what breaks); its answer decides whether {2, 3} enters the state menu.

- 2026-12-09 · hybrid · "state 저비트도 찾아봐 아니면 W / KV / state 의 메모리 사용량을 분석해봐 seqlen, batch size 등에 따라서"
  - acted on: analytic W / KV / state memory model of Qwen3.5-2B over seqlen and batch (scouts/261209-0520-lowbit-state-uOgL/memory_model.md); byte caps of hybrid experiments name their (batch, seqlen) regime.

- 2026-12-09 · hybrid · "hybrid 모델 weight quant 는 뭐 좋은게 없나? 왜 rtn 쓰는 거임"
  - acted on: hybrid weights use a calibrated quantizer (the project's AWQ + GPTQ path, as on Transformers; Hadamard-rotation + GPTQ as in Quamba2 / WarpQuant is the next comparator), RTN only as a reference row; E-0061 revised (r1) before data; E-0059's RTN-based findings are flagged as RTN-specific until re-checked.

- 2026-12-09 · all · "AWQ 매번 새로 만들지 말고 table 방식을 쓰든지 하면 되잖아 그리고 linear attention, hybrid model 에 쓰는 standard 한 quantization 이 뭐냐니까? 그걸 기반으로 진행ㅎ냉냐니"
  - acted on: Transformer weights come from the precomputed AWQ table (E-0062 r1); the hybrid stack is built on the standard per-component quantizers of the literature / released checkpoints (proposal scouts/261208-2245-hybrid-components), and every hybrid prereg names which standard it follows.

- 2026-12-09 · hybrid · "하이브리드 모델 양자화에서 W/KV/state 가 seqlen (16, 32, 64, 128K), batch 에 따라 메모리를 얼마나 먹는지 분석해봐"
  - acted on: knowledge/hybrid_memory_model.md (Qwen3.5-2B, Qwen3.8-27B, Qwen3.6-35B-A3B; 16-128K x batch 1/4/16/64).

- 2026-12-09 · Transformer · "지금 transformer kv 캐시쪽 연구를 우리 kv 캐시 압축에 확장 할만하지 않나?" + "아니 dense model w kv joint 압축에 최신 kv 캐시 연구를 확장할만하지 않냐고" + "hybrid 도 물론 고려하면 좋지만"
  - acted on (PI 15:35): dense W+KV joint allocation gets its own lane next to T-4 (Q-013 default "T-4 first" relaxed: GPUs freed by E-0067 go to whichever of the two has a gated question first); latest KV-cache research enters as search METHOD / METRIC (rate-distortion allocation, length-progressive KV precision, cliff-aware scores), not as menu items (D-014); scout batch dense-wkv-mQfg.

- 2026-12-09 · Transformer + hybrid · "pmqkv 도 확장하는게 좋을거 같은데" (= PM-KVQ, arXiv:2505.18610)
  - acted on (PI 15:40): two PI candidates to the value gate with batch dense-only-CuA3: PI-6 dense joint W + progressive-KV allocation (PM-KVQ extended to weights) vs knapsack and PM-KVQ at equal peak memory on long-CoT; PI-7 PM-KVQ's progressive schedule on a hybrid (Qwen3.5-4B, Q-014 long-generation protocol). The user's request supersedes D-014 for this axis.

- 2026-12-09 · hybrid · "그럼 stage quant 의 경우는 수학적인 모델링이 가능할거 같은데" (= recurrent-state quantization)
  - acted on (PI 19:40): PI-12 to the value gate — an analytic error-propagation model of quantized GDN state (rounding bias / erasure + correlated rounding transported through the delta-rule transitions + KV write-through) used as the per-head allocation and codec-choice metric, tested against GGA and PACE.

- 2026-12-09 · hybrid · "weight KV는 2~4를 일단 고려해봐 state 는아직 잘몰라서 얼마나 할지 모르겠는데"
  - acted on (PI 19:55): T-4 allocation menu = W {2,3,4} b (AWQ/GPTQ; note E-0061: 2B W2 g128 gave malformed outputs, so W2 needs a stronger quantizer or is a boundary arm), KV {2,3,4} b (KIVI); state width left open and decided by evidence: current menu {GGA@44 4.75 b, GGA@44+PW-S8 5.78 b, PACE48 6.44 b, 8 b} (E-0067: zero-byte Weyl fails below 8 b, buffered ~6 b reaches fp at 8K dev), with C-0155 (E-0072, 6 b anchored + Weyl) and the state-model candidates deciding the lower end.

- 2026-12-09 · hybrid · "2비트의 경우는 AWQ asym clipping 을 쓰는걸 고려해도됨 아니면 autoround 같은 학습형 도 고려해도 되기는 함  일단"
  - acted on (PI 20:00): W2 arms use AWQ asymmetric + clipping search (and AutoRound, a learned rounding, as the alternative) instead of plain AWQ+GPTQ g128, which gave malformed outputs on 2B (E-0061).

- 2026-12-10 · hybrid · "awq assymetric clipping 을 적용하고 있는 거지"
  - acted on (PI 02:12 UTC): answered (dense table and E-0076 clip arms yes; hybrid W4 no) and E-0081 measured W4 with it (short +.023 n.s., 16K thinking -.107): the hybrid W4 keeps GPTQ.

- 2026-12-10 · all · "어떤 벤치마크와 테스트를 해야할지 제안해봐"
  - acted on (PI 02:58 UTC): suite proposed to the user (MATH-500 thinking; RULER hard subtasks and HELMET at 32K / 128K; MRCR); E-0083 screens which of them separate KV4 from KV2 before any verdict item is spent.

- 2026-12-10 · dense · "왜 hybrid 모델만 고려하고 dense 쪽은 고려안하는 거임"
  - acted on: Q-018 (dense gets the next freed lanes; at least half of them until a dense verdict exists); PI-17 to the gate.

- 2026-12-10 · all · "긴 생성이라는게 long context generation 을 고려해야 하는지? math나 gpqa mbpp는 짧은 context generation task아닌가"
  - acted on (PI): correct; MATH / GPQA / MBPP are short input + long output. The primary evaluation regime is long input (16-128K, D-007) + long output; short-input reasoning is secondary.

- 2026-12-10 · all · "왤케 정리가 안되지? 긴추론 할려면 긴추론의 벤치마크를 골라야 하잖아" + "범위가 넓어서 다룰게 많은건 아는데 좀 중구난방임"
  - acted on: Q-019. One question (which W + KV allocation is most accurate on long reasoning at equal peak memory), one benchmark set chosen first (E-0087), then one baseline table, then one method contest. Scope: raises long reasoning; long-context and state-mechanism work waits.
- 2026-12-10 · all · "저비용 longcontext 태스크가 뭐가 잇지?" + "일단 16K 이상을 고려중임"
  - scope: long-context work (input length) is considered at >= 16K tokens; cheap tasks first (RULER vt / json_kv / multi-key NIAH / cwe, BABILong, LongProc short-output tiers). Runs after the Q-019 stage-2 tables unless the user says otherwise.
- 2026-12-10 · all · "긴 입력 하나 긴 출력 하나 태스크씩 돌리면 될거 같은데 그럼 비용이 얼마나 되는지 확인할 수 있나? 뭐 16K/2K 랑 8K/8K 정도?"
  - acted on: E-0091 revision 5 = two cells (html_to_tsv 16K/2K, countdown ~6.5K/8K).
- 2026-12-10 · all · "긴출력은 다양하게 출력량도 고려해서 적당히 골라봐,  긴입력 태스크는 약간 출력있으면 좋겠는데"
  - acted on: E-0091 p3 (CPU lengths, results/probes/p3_tasks.md) -> proposal 12-10 11:30: long input = LongProc html_to_tsv 2k (116 items >= 16K, gold ~1.6K), LongBench v2 16-64K subset with thinking, LooGLE summarization (345 >= 16K, ~250 out); long output (rule-scored, spread) = LongProc path_traversal 2k (~1.4K), travel_planning 8k (~5.2K), countdown 8k (~7.7K), tom_tracking 8k (~8.2K), LiveCodeBench v6 + ZebraLogic large grids + AIME (reasoning, ~10K+, lengths to measure on GPU). Judge-scored sets (HELMET summ, LongWriter, HelloBench) left out (GPT-4o cost).
- 2026-12-10 · all · "긴입력도 seqlen을 늘려서 메모리를 늘리는게 아니라 배치를 늘려서 메모리를 늘릴수도 있는거 아녀 그럼"
  - acted on: memory regime = B x (P + G) for long-input tasks too; long-input allocation tiers are set at a batch (e.g. 16-32K inputs at B = 8-24, KV-dominated), separately from the input length that sets how hard the task is. Applies to the long-input stage-3 prereg (after E-0094).

## 2b. Weak for this project
<!-- proposed by the PI on 12-07 from the engine-era records; the user confirms or edits (decisions Q-002) -->
- Another fidelity-to-FP16 reading of prose (about 100 attempts, G-0001..; every one ranks the knapsack below s0le at 5.155 / 5.762).
- A selector over the existing verdict-scored pool (its oracle already loses by 1.01 / 0.92, C-0003).
- A verdict diagnostic with no search metric or method downstream (T14 / E-0027: floor and parser effects, no decision changed).
- An accounting audit of past runs that cannot change a future allocation (C-0142: no past run applied the screen).
- Coverage / diversity variants of the stage-2 proposal step without a model of why productive proposals cluster (E-0034, E-0041).
- Repeats of graveyard items (`knowledge/graveyard.jsonl`, `context/LEDGER.md`) without a met `revive_if`.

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
- Compute: SLURM.
  - Probes: L40S, QOS normal. The actquant docker image does NOT run on RTXPro6000.
  - Benchmarks: A100-80GB or H200, QOS add_hpgpu. Same GPU type within any comparison.
  - The queues are congested (hundreds pending), so expect hours of waiting.
- GPUs are plentiful (PI, 12-03): many Slurm GPUs may be used at once. Total GPU-hour budget for this charter: 1500 GPU-h (`budget.gpu_h_cap`).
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
- 60 % of the GPU budget spent with zero supported hypotheses.
- Or: a metric-free uniform sample shows no knapsack-beating config at either target, AND no supported mechanism explains the knapsack's win. The direction then pivots to the search SPACE.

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
