# Directives (from the user)

> Every instruction the user gives about HOW to work (process, reporting, resources, rules for calls), recorded
> before acting on it. Research content (a goal, a direction or topic to consider, a success criterion) goes to
> CHARTER.md section 1 instead (folded in; verbatim words in process/goal_sources.md), where scouts and gates read it. Active ones first; a new one that replaces an old
> one says so and the old one moves to Retired. Scope: PI (the session), exec (executor briefs), audit, scout, gate, all.
> Every entry stays verbatim; a later one that changes only some clauses leaves the rest in force (see PROCESS.md).
> Tidied at every hourly check: overlapping entries merged into one (`merged D-a, D-b — <rule>`), Active <= 3 KB.
> D-002..D-014 were carried over from the engine-era file (archive/engine/process/directives_engine.md) on 12-07;

## Active

### Current set (PI readings)
- Reply/work: Korean, plain words (D-050, D-075); never wait for the user, decide with the best-supported default and record it (D-052).
- Cadence: hourly progress + kit pull + push of records to rloop-records (D-015, D-035); GPU/result check <= 30 min (D-049).
- GPUs: keep busy with gated questions (D-046, D-047); gs15 first, then Slurm A100-80GB / H200 / H200-ZT / B200 / RTXPro6000, ~48 GB cards only if needed (D-064, D-085); one item set = one GPU type for all its arms (D-083, D-085); gs14 only kernel tests (D-033); measurements use every free gs15 GPU, one arm per GPU, engine work takes GPUs as they free (D-090 + correction).
- Cleanup/assets: every task removes temp files (gs15 /SSD, Slurm /login2-data, /data-store1) (D-022, D-023); models to /SSD/huggingface (D-051).
- Ops: D-011 stays except "never RTXPro6000" (superseded by D-064): no sacct / pkill -f / pgrep -f / find /; kill exact PIDs; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit files of running jobs; 4 CPUs per GPU; no --time; 64 GPU-h per experiment (D-013); smoke every probe on one item (D-010); gs15 runs in aqrl_main (/NAS, /SSD, IS_SANDBOX=1), one tf5 image (D-027, D-039, D-041, D-044); KIVI = sdpa / FA2 only (D-030); HQQ cache unused (D-021); results also in search/PROJECT.md (D-012).
- Research: hypotheses from named observations + stated theory, literature-verified, nearest previous attempt named, knapsack baseline only (D-002, D-003, D-008); never judge by the average: per task, tokens, logits (D-004); no J metrics, no benchmark data in calibration, no racing (D-005); memory a hard bound, stage-2 50 x 200 (D-006); retrospective upper bound before any selector (D-009).
- Speed: fastest accepted path, packed + fused kernels + largest batch (D-070, D-077); acceptance = codec-oracle match, small logit diff, accuracy within noise, not bitwise (D-081); rerun on the fast engine (D-082); launch at smoke, reviews in parallel (D-074); generation never shortened (D-053); +1% of a memory tier counts as at the tier (D-056).
- Method/scope: research on vLLM fake quant (codec-exact KV + state), memory from codec bytes; packed engine for measured memory (D-088); dense keeps its own batch-invariant packed engine (D-054, D-055); vLLM-class throughput (D-087; CHARTER D3 sets the number); scope = KV x state joint only, then review with the user, no new directions, gap/PoC work paused (D-089, D-078); PoCs before baselines (D-075, D-076).
- Codec: KIVI 2/3/4 + Hadamard (D-057, D-058), g128 (D-084); "AWQ" = actquant asym-clip, baselines named (D-059); flash-linear-attention ok, no kernel-path mixing in a comparison (D-065); ThinK pruning, g32/64/128 on dense, paused (D-060).
- Benchmarks (CHARTER 3b): long output MATH (+ ZebraLogic, D-066/D-067) cap 16,384, bins <4K/4-8K/8-16K/capped; long input HELMET (+ RULER-hard) up to 64K (D-091; 128K deferred); reported separately; MATH alone not enough (D-066..D-069, D-086).

### Verbatim active entries
- D-110 · 2026-12-15 03:5x · all · "그리고 뭐가 필요하면 KV state joint optimization 에 대한 근거나 motivation 같은게 필요함 길이별 분석이나 구성요소별 양자화 민감도 같은거 갑자기 우리 method 를 써야한다고 들이대는 건 이상하잖아" — PI reading: before pitching a method, build the motivation evidence for joint KV x state optimization: (a) length analysis (memory share of KV vs state vs output length; KV-only / state-only / joint error growth by generation position; accuracy by length bin), (b) component-wise quantization sensitivity (KV K vs V per attention layer, state per GDN layer / head / width, decay vs sensitivity, heavy tails), (c) why separate allocation is suboptimal (best split moves with cap and length; interaction). No decode replay (D-108).
- D-109 · 2026-12-15 03:4x · all · "λ 공동 계획 31개 <- 이거 베이스라인 없어서 돌리는 건가? 많이 안돌려도 될거 같은데 GPU 가 남아돌지 않는이상 적당히 돌리셈" — PI reading: E-0124 accuracy is comparison data only: cut to the lambda=4 picks (96 / 128 / 160) x seed 0 (+ the 96 seeds already running), at most 1 GPU and only free GPUs; more seeds only when GPUs sit idle.
- D-108 · 2026-12-15 03:3x · all · "디코딩은 절대 쓸생각없으니 꿈도꾸지마셈그냥 이렇게 비효율적인걸 쓸수있다 생각함?" — PI reading: no token-by-token decode replay for any JSD / cost scoring, ever (no new decode-replay runs, no decode fallback, no stride-1 reference runs). Scores come from prefill / strided teacher forcing only; fidelity is checked against numbers that already exist (accuracy of measured cells, stored p6 JSD), not new decode runs. Accuracy itself still needs real generation.
- D-107 · 2026-12-15 02:2x · all · "DP 결과값 계산에 사용할 수 있잖아 단순 additive 하게 하는거말고" — PI reading: use the propagation model INSIDE the DP objective (non-additive): error carried through depth (per-layer gain on incoming error), state steady-state accumulation over T, KV x state cross terms (quadratic form e^T F e), not a plain sum of unit costs; validate predicted vs measured JSD against the additive DP.
- D-106 · 2026-12-15 01:5x · all · "NSGA는 나중에 고려해도되고 DP 기반으로 일단 PoC 진행해도 됨" — PI reading: the one-search PoC is the 2-D MCKP DP (E-0128 p3 line); NSGA (E-0128 p1 search) is deferred (its helper stopped; tooling kept); DP picks go end to end: unit costs from the fast long JSD -> front -> lookups at caps -> accuracy vs K3-fp32, S20/S30, PK.
- D-105 · 2026-12-15 01:4x · all · "그리고 state kv joint quantization 에 대한 수학적인 모델링이 필요함 관련 연구를 찾아서 프로세스 밟아봐" — PI reading: a theory-grounded model of how KV-cache and recurrent-state quantization errors (per unit / head, per width) propagate to the output over long generation and combine (additive or not), usable as the objective / cost model of the one joint search (D-104, E-0128 DP/NSGA); run the kit process: literature reader refresh -> two-scout batch -> pre-gate attack -> value gate -> First test.
- D-104 · 2026-12-15 00:4x · all · "lambda 탐색도 별로임 multi obj opt처럼 한번의 탐색만 해야함" — PI reading: no exchange-rate (lambda) sweep and no per-cap/length re-search; ONE multi-objective search (NSGA2 + surrogate, as search.py does for W/KV) over the joint KV-unit x state-head encoding with objectives (long JSD, KV bytes/token, state bytes) -> one Pareto archive; any (cap M, length L, batch) is a lookup on that archive (min JSD s.t. state + L x KV/token <= M). Supersedes the lambda knob of D-103 / E-0124 / E-0127 (E-0124 JSD + accuracy of its plans kept as data and seed points; E-0127 p2 dropped).
- D-103 · 2026-12-14 23:1x · all · "탐색 자체는 메모리나 길이를 고려안하는게 낫지 않나? 메모리 길이마다 탐색을 할순 없잖아" — PI reading: the search must not be redone per (memory cap, length); search ONCE for a cap- and length-agnostic policy (a single exchange rate / one joint downgrade order over KV units and state heads, from calibration), and derive the allocation for any cap and growing length by rule (greedy by marginal error per byte, applied online as tokens grow); validate the one policy at several caps and lengths.
- D-102 · 2026-12-14 22:3x · all · "그래 GS15 GPU 1개 정도는 빼서 커널 패킹 엔진 최적화용으로 사용해" — PI reading: gs15 GPU 7 is reserved for speed work (packed engine E-0126, fast fake-quant path E-0125, kernels); research helpers do not launch there (E-0122 limited to 2,4; E-0124 0,5 + freed 1,2,4).
- D-101 · 2026-12-14 22:3x · all · "커널 패킹 엔진 등 실험 속도와 관련된건 제발 극한으로 최적화하셈" — PI reading: every speed-related tool (vLLM fake-quant runner, packed KV x state engine, kernels, job packing / batching, tails) is optimized to the limit, not to a bar: targets are A0-level or better for fake-quant arms and the hardware roofline for the packed engine; profile every step, remove host syncs / graph breaks / extra launches / idle tails, use the largest batch that fits, overlap jobs; exactness per D-081 (small differences allowed, equivalence reasonably assured). Applies to all executors and briefs.
- D-100 · 2026-12-14 22:2x · all · "kv state joint 패킹 커널 최적화도 진행해 slurm 으로 하든가 gs15로 하든가" — PI reading: resume D3 (packed engine, paused by D-087/D-089) in parallel: extend the packed KV + state engine (engine98x) to JOINT plans (per-head mixed state widths incl. fp32 heads, KIVI g128 KV widths {2,3,4} per unit, progressive/static KV) and optimize toward >= 6,000 tok/s per RTX PRO 6000 for every joint arm with codec exactness; Slurm or gs15, whichever is free.
- D-099 · 2026-12-14 21:5x · all · "왜 계속 실험을 KV 따로 state 따로 진행하려는 거임 제발 섞어서 보셈" — PI reading: stop treating KV schemes and state plans as separate axes crossed in a grid; generate and measure JOINT plans (KV width per unit x state width per head chosen together under each cap, as one allocation), search over them (exchange rate between KV and state bytes, target length) with the long-horizon JSD score, and report the joint pick vs the corners (K3-fp32, PK+S20/S30, PK).
- D-098 · 2026-12-14 14:5x · all · "코덱스 걍써라" — PI reading: keep using Codex for every role as the kit says (scouts, gates, repairs, reviews) regardless of the 7-day window forecast; do not ration it or switch roles to Claude in advance; only report when the window is actually full.
- D-097 · 2026-12-14 10:xx · all · "kv 는 4 3 2 하고 마찬가지로 mixed 가능하면 해" — PI reading: KV uses the {4,3,2}-bit menu (not 16/8) and may be mixed per layer / head / K-V like the state plans; measure and search the joint KV-plan x state-plan surface (E-0121).
- D-096 · 2026-12-14 10:xx · all · "긴입력은 64 128k까지 가보고, state kv합쳐서 trade off를 본건가? 탐색을 할거면 score 를 jsd를 쓰든 strided jsd를 쓰든 해야하지 않나?" — PI reading: (1) long-input check extends to 64K and 128K (D-086's 16K/32K long-input bound widened; long output stays <= 16K); (2) the D-095 search needs a cheap score (JSD / strided JSD vs the fp teacher) that must first be shown to rank the measured (cap, state plan) cells like accuracy, within each cap, before any search uses it.
- D-095 · 2026-12-14 03:xx · all · "kv state 세팅과 별개로 어떻게 특정 메모리 및 늘어나는 토큰 수에 맞춘 최적의 KV state 최적화 세팅을 탐색할건지에 대한 방법도 필요함 이에 대해서도 관련 최신 연구 반영해서 프로세스 밟아봐" — PI reading: besides which KV / state settings exist, D1 needs a SEARCH METHOD that finds the optimal KV x state setting (schedule) for a given memory cap and growing output length; run the gate process on it with current literature (scout batch 261214-03xx-search, literature refresh first).
- D-094 · 2026-12-13 23:xx · all · "아니 지금 여러 메모리 상한에 맞춰 출력 토큰수가 늘어날때마다 kv, state 를 공동으로 최적화 하는 거에 대해 필요한 거나 gap hypothesis 를 세워서 프로세스를 진행하라니까?" — corrects the PI: the problem is a FAMILY of memory caps (several budgets), and at each cap KV AND state are re-optimized jointly as output tokens grow; run the gap / hypothesis process on exactly that (requirements first). Single-budget, KV-only work (E-0116) is not this question.
- D-093 · 2026-12-13 20:xx · all · "왜물어보는거임?" — after the D-092 considerations, the PI asked whether to run the two proposed experiments; the user expects the PI to proceed without asking when the next step follows from an accepted direction.
- D-092 · 2026-12-13 19:xx · all · "일단 특정 메모리가 정해졌을 때 출력 길이가 늘어날때 마다 KV 와 State 를 최적화 하는 상황으로 정하고 이에 대해서 고려해야 할게 뭐가 있는지 확인해봐 필요하면 codex 랑 논의해서 프로세스를 밟아도 됨" — answers the D-089 review: problem setting = fixed memory budget, KV + state re-optimized as output length grows; first step = list what must be considered (gap process with Codex allowed).
- D-091 · 2026-12-13 04:5x · all · "긴입력은 더 늘려야 겠는데? 64K 128K 해봐" then "64K 까지만 해봐 일단" — long-input measurements extend to 64K (HELMET); 128K deferred. Replaces only the "inputs <= 32K" clause of D-086.
- D-002 · 2026-12-02 · all · "Observation, Research Gap and Hypothesis are the MOST important part. Verify every gap against literature found in this session. Derive hypotheses from named observations + a stated theory, not post hoc from a losing cell."
- D-003 · 2026-12-02 · all · "Consider previous attempts (context/LEDGER.md, knowledge/graveyard.jsonl) and name the nearest previous attempt for every proposal. Part swaps, hybrids and allocation-matched configs were already done (Nov 4-18, Dec 1-2). Never again: the knapsack is a baseline only."
- D-004 · 2026-12-01 · all · "Never judge by the averaged score alone. Every rule names per-task results at every budget, generated tokens / output types, and a logit reading that can change the decision."
- D-005 · 2026-11-28 / 11-01 · all · "No J variants as new search metrics. No benchmark data in calibration or selection. No racing / partial-document scoring."
- D-006 · 2026-11-24 · all · "Stage-2 search budget is 50 x 200, no extension rounds. Memory is a hard upper bound (memory <= b) for every arm."
- D-008 · 2026-11-05 / 11-06 · all · "Start from a mathematical model of perturbation, propagation and task effect. Check related work before spending compute. No additivity / decomposition analyses. Stage 1 is not the default suspect: show allocation-level reach failure at a SIMILAR budget AND that allocation-matched configs lose, before blaming stage 1 (but never build knapsack-matched configs)."
- D-009 · 2026-12-02 · all · "Before ANY selector proposal: compute its retrospective upper bound inside its permitted candidate set (R14: the five independent arms' oracle loses by 1.01 / 0.92)."
- D-010 · 2026-12-02 · exec · "Smoke-test every new probe on one item before submitting (12-02: OOM + missing no_grad cost a run)."
- D-011 · 2026-12-02 · exec · Operations and security (as recorded): probes on L40S (QOS normal); benchmarks on A100-80GB / H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60); never RTXPro6000; 4 CPUs per GPU; no --time; never sacct, `scontrol write batch_script`, pkill -f / pgrep -f, find /; kill only exact PIDs; cancel only own job ids; ghost-container cleanup after scancel of a running docker job; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit a file used by a running job in place; LONGBENCH_MAXLEN=16384 on every LongBench run; commit only when the user asks.
- D-012 · 2026-12-02 · PI · "Record results in this project's knowledge/ AND append a dated one-line pointer to /login2-data/leesangjun/SJ/actquant/search/PROJECT.md before the anchor '- Next: stop selection-only variants;'."
- D-013 · 2026-12-03 · all · "GPUs are plentiful; use many Slurm GPUs in parallel. Budget 1500 GPU-h total, 64 GPU-h per experiment." (+ 12-03 02:30: the prospective verdict uses the task families that still have verified fresh items — json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150 — reported per task with tokens and logits, labelled 'fresh six-task'; LongBench-16K, msmarco, TREC only on the historical panel; success = positive lower bounds at 5.155 and 5.762 on the fresh six-task verdict plus no significant loss on the historical panel.)
- D-015 · 2026-12-07 · PI · "check progress and template update for every hours, 그리고 목표가 뭔지 설명해봐"
- D-022 · 2026-12-07 · all · "@/login2-data/leesangjun 에서도 작업 마다 임시파일 같은거 지우도록"
- D-023 · 2026-12-08 · all · "GS15 GPU 0~8 및 slurm 사용하면서 진행해, 진행할 때마다 임시 파일들: gs15 @/SSD , slurm @/data-store1/leesangjun 등을 정리" (repeated with "slurm @/login2-data/leesangjun")
- D-027 · 2026-12-08 · all · "도커는 최대한 새스택에 맞추는 방향으로 진행해"
- D-030 · 2026-12-08 · all · "kivi 쓰면 그냥 sdpa 혹은 fa2만 쓴다고 생각하셈 그냥 attn 은 절대 안쓸거임"
- D-033 · 2026-12-08 · all · "gs14가 l40s 인데 커널 테스트 같은거만 gpu 자리나면 쓰셈 기본적으로는 gs15 위주로"
- D-035 · 2026-12-09 · PI · "매시간 github 업데이트"
- D-039 · 2026-12-09 · all · "그냥 컨테이너 하나만 쓰면 되잖아 왜"
- D-041 · 2026-12-09 · all · "docker container 만들라고 글고 왜 아직도 작업마다 도커 처만들고 있는데" + "docker 에 /NAS 랑 /SSD 연결 하라고"
- D-044 · 2026-12-09 · all · "다음부턴 컨테이너 만들떄 is sandbox 설정하셈 bypasspermission 쓰게"
- D-046 · 2026-12-09 · PI · "GPU 많으니까 기존 제안되거나 새로운 gap idea 등 제안해서 테스트 해 목표가 뭔지 알지?"
- D-047 · 2026-12-09 · all · "slurm 에서 진행하던 @/SSD/actquant/rloop 을 여기서 진행, 1시간 마다 progress 확인 및 템플릿 업데이트 확인, 기존 아이디어, gap 등 을 참고하고 새로운 걸 제안하여 GPU 놀리지 말고 계속 테스트 할것"
- D-049 · 2026-12-09 · PI · "1시간 체커 말고도 GPU 체크 나 결과 체크도 해야지"
- D-050 · 2026-12-09 · PI · "한글로 작성해 그리고 지금 프로젝트 목표가 뭐지?"
- D-051 · 2026-12-09 · all · "모델은 /SSD/huggingface 에 받으라고"
- D-052 · 2026-12-09 · PI · "근데왜 내 대답을 기다리는 거임?"
- D-053 · 2026-12-10 · all · "일단 입력이 많은거랑 출력이 많은거 둘다 고려해야 할거 같은데 출력이 많은 거는 빠르게 할 방법이 없나?" + "생성을 줄이는 건 좀 아닌거같은데"
- D-056 · 2026-12-10 · all · "메모리는 딱 안맞춰도 됨 대충 작은 오차는 반영해도 됨"
- D-057 · 2026-12-10 · all · "일단 KIVI 2 3 4 가 그럼 dense 및 hybrid kv 캐시 방법으로 쓰는 거지 그럼"
- D-058 · 2026-12-10 · all · "그럼 KV 는 KIVI 2 3 4 + hardmard 로 설정하자"
- D-059 · 2026-12-10 · all · "hybrid 모델 weight quant 는 아직도 AWQ (원본) GPTQ 쓰나? 앞으로 AWQ 는 우리의 actquant 식 AWQ asym clipping 을 말하는 거임" + (clarified 12-10) "정확히는 우리의 방법에서 AWQ는 이거만 지칭하는 거임 베이스라인은 따로 명시적으로 함"
- D-060 · 2026-12-10 · all · "프루닝 지원하게 하면 되잖아"
- D-064 · 2026-12-11 · all · "계속 진행하고 GS15 를 우선적으로 사용하고 A100-80GB, H200, H200 zt, B200, RTXPro6000 등을 위주로 사용하고 필요하면 50GB급 사용"
- D-065 · 2026-12-11 · all · "flash-linear-attention 이거 설치해도 됨"
- D-066 · 2026-12-11 · all · "벤치마크도 수학만 보는게 아니라 다양하게 보자고 했었는데? dense 의 경우 긴 입력 / 긴 출력 나눠서 봐야 하고"
- D-067 · 2026-12-11 · all · "긴출력은 수학을 포함해서 골라보고, 긴입력을 추천해봐"
- D-068 · 2026-12-11 · all · "긴 입력을 LongBenchv2 랑 RULER hard로 일단 해보자"
- D-069 · 2026-12-11 · all · "일단 그렇게 3개하고, 긴 출력은 실행 시간 까지 고려해서 다양한 범위로 제안해봐"
- D-070 · 2026-12-11 · all · "batch 는 반드시 최대한 맞춰서 빠르게 실험 결과 얻을 거임"
- D-075 · 2026-12-12 · all · "왜 계속 벤치마크나 베이스라인에 집중하냐고 PoC에 집중해야지" (+ "한글로 쓰라고")
- D-076 · 2026-12-12 · all · "밤동안 그럼 3에 대해 PoC 집중해서 해봐 4는 gap 이 뭔지 정확히 파악하고 그에 따라서 진행할거를 진행하고" + "3을 하고 필요에 따라 1 2를 진행해"
- D-077 · 2026-12-12 · all · "항상 패킹과 커널, 배치 등을 사용해서 최대한 실험을 빠르게 하는게 가장 중요하다고해 물론 커널, 패킹 등이 정확도를 보장 하는 걸 전제로 말하는 거임"
- D-081 · 2026-12-12 · all · "차이가 미세하게 나도 되니까 적당히 보장만 하고 최대한 실험 빠르게 하는 걸 진행하라고"
- D-082 · 2026-12-12 · all · "빨라지면 실험을 걍 다시 해도 되니까말야"
- D-083 (PI under D-079 / D-081, user "더 빠르게 하는 방법 없나?") · 2026-12-12 · all · widen the GPU pool: an experiment may run on B200 / H200 when ALL its arms run on that one GPU type and engine98i passes its acceptance there (x13-acc-B200 / -H200); continuous batching on 200-item jobs instead of 100-item shards; MF 256 if faster.
- D-084 · 2026-12-12 22:3x · all · "kv는 g128로 해라 걍 다시 측정해도 됨"
- D-085 · 2026-12-12 23:0x · all · "h200 써도 됨"
- D-086 · 2026-12-12 23:3x · all · "아 16k 32k 생성은 안해도됨" + (clarified) "긴 출력을 16k 이상 하지 말라고 긴입력은 16k 32k 까지 하고"
- D-087 · 2026-12-13 00:2x · all · "그냥 지금 벤치마크 멈추고 vllm급 처리량 나오는거 집중해" + "vllm 급 처리량 나오게 gs15 다써서 빨리 해결하라고"
- D-088 · 2026-12-13 00:4x · all · "이정도면 그냥 kv state fake quant하고 vllm 돌리는게 낫겠는데?"
- D-089 · 2026-12-13 01:2x · all · "kv state 공동 최적화 까지만 하고 보자"
- D-090 · 2026-12-13 02:1x · all · "긴출력 긴입력 vllm fake quant 기준으로 kv state joint 측정해, GPU 1개로 그리고 kv state 엔진 최적화 계속 진행하고"
- D-090 correction · 2026-12-13 02:5x · all · "돌리라고, 내가 GPU 1개만 쓰라했나?"
- D-021 · 2026-12-07 · all · "HQQ 캐시는 애초에 작동안하는 거임 나중에 고려해도 됨"
  - PI reading: HQQ KV cache is not used; may be reconsidered later (still true).
- D-054 · 2026-12-10 · all · "아니 말했잖아 dense 쪽은 vllm 을 못쓴다고 우리 단계에서 이걸 해결 못하냐고" + "일단 진행해봐"
  - PI reading: dense cannot use vLLM, so our own engine must be batch-invariant; D-088 replaces this only for hybrid research runs (vLLM fake quant); for dense it stays until the user says otherwise (D-060 pruning, paused by D-089).
- D-055 · 2026-12-10 · all · "패킹 커널 적용한거라 생각하셈 dense 는 이제 packing kernel 반드시 적용할거임"
  - PI reading: dense measured-memory runs use the packed KIVI kernel; D-088 reverses it only for research iteration (fake quant, codec-exact); the packed engine stays for measured-memory claims.
- D-074 · 2026-12-12 · all · "왜 빠르게 실험 돌릴수 있는데 그걸 계속 반영하지 않는 거지?"
  - PI reading: launch at code + smoke, reviews / gates in parallel and their fixes go to the next run, never block idle GPUs; use the fastest accepted engine (D-077, D-081). Also a PROCESS.md rule.
- D-078 · 2026-12-12 · all · "실험 결과 보고 필요하면 Gap 과 PoC 더 진행하고 또는 KV 동적 할당에 대한 Gap 찾고 PoC 해도 됨"
  - PI reading: after E-0100, gap + PoC work (incl. the dynamic-KV-allocation gap) is authorised; D-089 holds new directions until the review, so it is paused, not withdrawn.

## Retired
- D-001 · 2026-12-07 · PI · "@/data-store1/leesangjun1/SJ/actquant/search 에서 @/data-store1/leesangjun1/SJ/ai-research-loop-template 을 업데이트하고 프로세스를 진행해" — done (migration to the template kit).
- D-016 · 2026-12-07 · all · "slurm gpu 만 사용하고 계속 시도해봐" (Slurm-only part superseded by D-023)
- D-017 · 2026-12-07 · all · "왜 글고 L40S 만 대기하는 거임 A100-80GB H200 RTXPro6000 / L40S RTX6000ADA A6000 등도 묶어서 써도 되잖아" — superseded by D-064.
- D-018 · 2026-12-07 · PI · "걍 이번에 도커 컨테이너 새로 만들자 RTXPro6000도 쓰고 최신 모델도 쓰게, dockerhub pytorch 컨테이너 추천해" — done (tf5 image).
- D-019 · 2026-12-07 · all · "그걸로 컨테이너 만들고 KV 캐시 구현해봐 필요하면 codex랑 같이 설계나 만든거 리뷰해도 됨" — done (E-0045).
- D-020 · 2026-12-07 · all · "추천으로 진행하고 코드 만들어, 그냥 트랜스포머 버전별로 나누든가 하든지" — done (E-0045).
- D-025 · 2026-12-08 · all · "root 정리했으니 다시 도커 받아서 해" + "니가 만든거는 지우고" — done 12-08.
- D-026 · 2026-12-08 · all · "아니 /login2-data/leesangjun 에 actquant tar 처럼 docker 만들고 그거 계속 쓰면 되잖아" then "아니다 알아서 해라" — superseded by D-027.
- D-028 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해야함" — done (E-0045).
- D-029 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해서 long context 되는지 확인" — done (E-0045).
- D-031 · 2026-12-08 · all · "추가로 기존 kivi kernel이 qwen2.5 에서 fake quant랑 차이가 좀 났거든? 커널쪽도 같이 건드려서 효율화 하셈 내기억으론 attn map 이 불안정해서 attn map 의 평균을 저장하면서 빼는 걸로 해결하려고 했었음" — done (E-0048).
- D-032 · 2026-12-08 · all · "그니까 packing과 kernel 을 가능하면 구현해봐" — done (E-0048).
- D-034 · 2026-12-08 · all · "고쳐야지 당연히" — done (defects fixed in tf5).
- D-036 · 2026-12-09 · all · "돌려도 됨" (reply to: check packed vs fake quant on the evaluation metrics: JSD, task accuracy, ranking of configurations) — done (E-0051).
- D-037 · 2026-12-09 · all · "2 3 4 비트를 확인하셈 pruning 도 가능하면 넣어서 하고" — done (E-0051).
- D-038 · 2026-12-09 · all · "3비트 패킹 hqq 참고해서 구현하면 안되나?" — done (E-0051).
- D-040 · 2026-12-09 · all · "slurm 이 점검이라 gs15 에서 진행할거임 정리 해봐" + "slurm 이 점검이라 gs15 aqrl_main docker 에서 진행할거임 정리 해봐" — Slurm maintenance over; superseded by D-064.
- D-041b · 2026-12-09 · all · (second entry that had the id D-041; renamed 12-13) "slrum 에서 진행되던 @/NAS/SJ/actquant/search 를 여기서 진행, 1시간마다 진행상황 확인 및 템플릿 업데이트" — venue superseded by D-062 / D-063 (cluster PI).
- D-042 · 2026-12-09 · all · "/SSD/actquant_rloop 도 지우셈" — superseded by D-051 / D-043 narrowing, done.
- D-043 · 2026-12-09 · all · "그니까 뭘 복사하고있었는데? 모델 같은 거는 SSD 에 받으라고" — superseded by D-051.
- D-045 · 2026-12-09 · all · "NAS 가 불안정하니 천천히 진행" + "최대한 빨리 진행해" — venue-specific, superseded by D-062.
- D-053 · see Active (kept live: generation is never shortened).
- D-057b · 2026-12-10 · PI · "huggingface/Qwen/Qwen2.5-72B-Instruct huggingface/models/Tongyi-DeepResearch-30B-A3B huggingface/models (이건 확인해보고) 지워도 됨" — done 12-10.
- D-061 · 2026-12-10 · all · "hqq는 3비트 패킹을 잘 처리하지 않았나? 관련해서 3비트 패킹 잘한 거를 좀 찾아봐" — done.
- D-062 · 2026-12-11 · PI · "cluster 로 다시 옮기게 정리좀해봐" — done (PI on gsai-login-2).
- D-063 · 2026-12-11 · PI · "PI를 이제 정지해" — gs15 PI stopped; resumed on the cluster.
- D-071 · 2026-12-11 · all · "이부분 테스트 해봐" — done (E-0100 feasibility).
- D-072 · 2026-12-12 · all · "적용하고 다시 다 재는게 더 빠르지 않음?" — superseded by D-082 / D-087 / D-088.
- D-073 · 2026-12-12 · all · "3은 중요하니까 좀 빨리 시작하셈 이거에 대한 PoC 가 중요하다고" — done (E-0100 closed).
- D-079 · 2026-12-12 · all · "최대한 성능 보장한채로 실험 시간을 줄일 방법을 찾으라고" — superseded by D-081.
- D-080 · 2026-12-12 · all · "0.013% 다르면 걍해도 되잖아" — superseded by D-081 / D-082 (engine98i).
- D-007 — moved to CHARTER 2a (12-08, kit fc5011e)
- D-014 — moved to CHARTER 2a (12-08, kit fc5011e)
- D-024 — moved to CHARTER 2a (12-08, kit fc5011e)
- engine-era 12-02 E-0001 implementation fixes, 12-02 CPU-only `rloop job` route, 12-03 E-0001 stop, 12-03 06:45 E-0002/E-0009 accepted failed + T08 stop, 12-04 14:00 E-0034 re-audit, 12-04 15:05 E-0027 failed + T14 low — experiment-specific, those experiments are closed (archive/engine/process/directives_engine.md).
- engine-era 12-03 02:30 (2) / 03:45 / 12-04 08:15 breadth rules ("at least three / four competing metrics or methods per answer, split into threads, up to 3 PoCs per synthesis") — superseded by D-001 (the kit: scouts + value gate, no quota, idle lanes filled). Their aim (new search METRICS / METHODS over the W/KV/pruning space, theory-derived) is in CHARTER §1-2.
