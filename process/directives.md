# Directives (from the user)

> Every instruction the user gives, recorded before acting on it. Active ones first; a new one that replaces an old
> one says so and the old one moves to Retired. Scope: PI (the session), exec (executor briefs), audit, all.
> D-002..D-014 were carried over from the engine-era file (archive/engine/process/directives_engine.md) on 12-07;
> their wording is as recorded there (the engine era did not keep the user's words verbatim).

## Active
- D-001 · 2026-12-07 · PI · "@/data-store1/leesangjun1/SJ/actquant/search 에서 @/data-store1/leesangjun1/SJ/ai-research-loop-template 을 업데이트하고 프로세스를 진행해"
  - PI reading: move this project (root /login2-data/leesangjun/SJ/actquant/rloop, session opened at actquant/search) from the rloop engine to the template kit (UPGRADING.md "From the rloop engine" + kit rows up to 86632a8), then run the PROCESS.md loop as PI. (The paths given are /login2-data/leesangjun/...; /data-store1/leesangjun1 does not exist.)
- D-002 · 2026-12-02 · all · "Observation, Research Gap and Hypothesis are the MOST important part. Verify every gap against literature found in this session. Derive hypotheses from named observations + a stated theory, not post hoc from a losing cell."
- D-003 · 2026-12-02 · all · "Consider previous attempts (context/LEDGER.md, knowledge/graveyard.jsonl) and name the nearest previous attempt for every proposal. Part swaps, hybrids and allocation-matched configs were already done (Nov 4-18, Dec 1-2). Never again: the knapsack is a baseline only."
  - PI reading: the value gate reads the graveyard and LEDGER for duplicates; scouts get it only through the charter's Out of scope.
- D-004 · 2026-12-01 · all · "Never judge by the averaged score alone. Every rule names per-task results at every budget, generated tokens / output types, and a logit reading that can change the decision."
- D-005 · 2026-11-28 / 11-01 · all · "No J variants as new search metrics. No benchmark data in calibration or selection. No racing / partial-document scoring."
- D-006 · 2026-11-24 · all · "Stage-2 search budget is 50 x 200, no extension rounds. Memory is a hard upper bound (memory <= b) for every arm."
- D-008 · 2026-11-05 / 11-06 · all · "Start from a mathematical model of perturbation, propagation and task effect. Check related work before spending compute. No additivity / decomposition analyses. Stage 1 is not the default suspect: show allocation-level reach failure at a SIMILAR budget AND that allocation-matched configs lose, before blaming stage 1 (but never build knapsack-matched configs)."
- D-009 · 2026-12-02 · all · "Before ANY selector proposal: compute its retrospective upper bound inside its permitted candidate set (R14: the five independent arms' oracle loses by 1.01 / 0.92)."
- D-010 · 2026-12-02 · exec · "Smoke-test every new probe on one item before submitting (12-02: OOM + missing no_grad cost a run)."
- D-011 · 2026-12-02 · exec · Operations and security (as recorded): probes on L40S (QOS normal); benchmarks on A100-80GB / H200 (QOS add_hpgpu, exclude n65,n84,n49,n80,n60); never RTXPro6000; 4 CPUs per GPU; no --time; never sacct, `scontrol write batch_script`, pkill -f / pgrep -f, find /; kill only exact PIDs; cancel only own job ids; ghost-container cleanup after scancel of a running docker job; never read HF_TOKEN, ~/.ssh, ~/.claude, ~/.codex/auth.json; never edit a file used by a running job in place; LONGBENCH_MAXLEN=16384 on every LongBench run; commit only when the user asks.
  - PI reading: the details live in process/site_notes.md (carried into every brief). `python -m rloop job` is gone with the engine (D-001): jobs are submitted with sbatch per site_notes.md.
- D-012 · 2026-12-02 · PI · "Record results in this project's knowledge/ AND append a dated one-line pointer to /login2-data/leesangjun/SJ/actquant/search/PROJECT.md before the anchor '- Next: stop selection-only variants;'."
  - PI reading: done by the PI at every close (step 8), not by executors.
- D-013 · 2026-12-03 · all · "GPUs are plentiful; use many Slurm GPUs in parallel. Budget 1500 GPU-h total, 64 GPU-h per experiment." (+ 12-03 02:30: the prospective verdict uses the task families that still have verified fresh items — json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150 — reported per task with tokens and logits, labelled 'fresh six-task'; LongBench-16K, msmarco, TREC only on the historical panel; success = positive lower bounds at 5.155 and 5.762 on the fresh six-task verdict plus no significant loss on the historical panel.)
  - PI reading: the 02:30 part was a PI-proxy answer to a charter question; kept active, listed in decisions Q-003 for the user to confirm.
- D-015 · 2026-12-07 · PI · "check progress and template update for every hours, 그리고 목표가 뭔지 설명해봐"
  - PI reading: every wake and at least once an hour (waits capped at 3600 s): the PROCESS.md hourly check incl. `git pull` of the template clone vs `Kit:`, then a short progress note to the user; explain the project goal now.
- D-016 · 2026-12-07 · all · "slurm gpu 만 사용하고 계속 시도해봐" (Slurm-only part superseded by D-023)
  - PI reading: GPU work runs only as Slurm jobs (no gs14 or other ssh servers); keep going with the loop.
- D-017 · 2026-12-07 · all · "왜 글고 L40S 만 대기하는 거임 A100-80GB H200 RTXPro6000 / L40S RTX6000ADA A6000 등도 묶어서 써도 되잖아"
  - PI reading: submit to several partitions at once: probes `-p L40S,RTX6000ADA,A6000 -q normal`; A100-80GB / H200 (QOS add_hpgpu) also for probes when that queue is shorter. RTXPro6000 stays out until one test job shows the actquant image runs there (CHARTER §5 records that it did not); arms compared across jobs still share one GPU type.
- D-018 · 2026-12-07 · PI · "걍 이번에 도커 컨테이너 새로 만들자 RTXPro6000도 쓰고 최신 모델도 쓰게, dockerhub pytorch 컨테이너 추천해"
  - PI reading: recommend a Docker Hub PyTorch base image for a new actquant image that runs on RTXPro6000 (Blackwell) and newer models; the build itself waits for the user's choice of base.
- D-019 · 2026-12-07 · all · "그걸로 컨테이너 만들고 KV 캐시 구현해봐 필요하면 codex랑 같이 설계나 만든거 리뷰해도 됨"
  - PI reading: build a new image from pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel + transformers 5.26.0 and port the KIVI / ThinK / HQQ KV-cache path to it (Qwen3 and Llama-3.1 first), in a copy of search/ so running jobs are untouched; Codex reviews the design and the code. Run as engineering experiment E-0045 (executors write code, the PI does not).
- D-020 · 2026-12-07 · all · "추천으로 진행하고 코드 만들어, 그냥 트랜스포머 버전별로 나누든가 하든지"
  - PI reading: base = pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel + transformers 5.26.0; the port is organised by transformers version (the 4.x path kept unchanged, a 5.x path beside it, chosen at import by transformers.__version__), developed in search_tf5 and merged into search/ only after acceptance and when no job uses search/.
- D-021 · 2026-12-07 · all · "HQQ 캐시는 애초에 작동안하는 거임 나중에 고려해도 됨"
  - PI reading: the HQQ KV-cache path is not used (it never worked); no further port / test work on it now. E-0045's acceptance (KIVI / ThinK configurations) does not depend on it.
- D-022 · 2026-12-07 · all · "@/login2-data/leesangjun 에서도 작업 마다 임시파일 같은거 지우도록"
  - PI reading: every call and job removes the temporary files it creates, including anything under /login2-data/leesangjun outside the project (scratch files, logs, caches, venvs made for one test); files it did not create are not touched.
- D-023 · 2026-12-08 · all · "GS15 GPU 0~8 및 slurm 사용하면서 진행해, 진행할 때마다 임시 파일들: gs15 @/SSD , slurm @/data-store1/leesangjun 등을 정리" (repeated with "slurm @/login2-data/leesangjun")
  - PI reading: GPU work may run on gs15 (8x RTX PRO 6000 Blackwell 96 GB, GPUs 0-7; ssh -F ~/.ssh/origin.conf gs02-gs15) as well as Slurm; supersedes D-016's "Slurm only". gs15 is shared with other users and the NLP project: a job takes only a GPU that is free (no process, < 1 GB used) when it starts. Every task removes its temporary files: on gs15 under /SSD (and its container / docker leftovers), for Slurm jobs under /login2-data/leesangjun and /data-store1/leesangjun.
- D-025 · 2026-12-08 · all · "root 정리했으니 다시 도커 받아서 해" + "니가 만든거는 지우고"
  - PI reading: gs15's docker disk was freed by the user: use docker images there (pull / build) instead of venvs on an existing image; delete what this project had made on gs15 (done 10:20: container aqrl_E-0046_setup, /SSD/actquant_rloop 5.9 GB; Slurm job 1750616 cancelled).
- D-026 · 2026-12-08 · all · "아니 /login2-data/leesangjun 에 actquant tar 처럼 docker 만들고 그거 계속 쓰면 되잖아" then "아니다 알아서 해라"
  - PI reading (the user left it to the PI): one image per stack, built once and saved as a tar in /data-store1/leesangjun/images with a symlink in /login2-data/leesangjun (as actquant_260518.tar), loaded wherever it runs (Slurm nodes, gs15): tf5 = built by E-0046 on gs15 now (Slurm blocked), saved as actquant_tf5_<yymmdd>.tar, the Slurm E-0045 build job then cancelled and its checks resubmitted on that tar; old stack on gs15 = the existing actquant_261031pro.tar (RTXPro6000 build) rather than a new tf4 image.
- D-027 · 2026-12-08 · all · "도커는 최대한 새스택에 맞추는 방향으로 진행해"
  - PI reading: the tf5 image (torch 2.11 cu128 + transformers 5.26) is THE image: new experiments, hybrid / linear models and gs15 runs use it; no old-stack image is built or loaded on gs15 (drops D-026's actquant_261031pro on gs15). The old Slurm image stays only for work already running on it (E-0038, E-0044 smoke and full run) and as E-0045's regression reference. Supersedes the old-stack part of D-026.
- D-028 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해야함"
  - PI reading: a REQUIRED deliverable of the tf5 port (E-0045): on Blackwell (RTXPro6000, sm_120, no flash-attn) the KIVI / ThinK path must run every phase (prefill, stride / chunked, fake-quant decode, packed GEMV decode) with memory that grows linearly in context length (no materialised L x L attention: torch flash backend where no mask is needed, mem-efficient where a mask is, FlexAttention or a custom kernel if those fail), verified at 16K and 32K against FA2 on L40S.
- D-029 · 2026-12-08 · all · "blackwell mem efficient 를 반드시 구현해서 long context 되는지 확인"
  - PI reading: D-028 plus a long-context check: on RTXPro6000 the ported path must actually run 16K, 32K, 64K and 128K contexts (D-007 range; Llama-3.1-8B to 128K, Qwen3-8B to its supported length with its rope scaling) and the report shows peak memory and the backend per phase at each length.
- D-030 · 2026-12-08 · all · "kivi 쓰면 그냥 sdpa 혹은 fa2만 쓴다고 생각하셈 그냥 attn 은 절대 안쓸거임"
  - PI reading: with KIVI the attention implementation is sdpa or flash_attention_2 only; eager attention is never used, so no code path, test or validation is needed for it (the tf5 port may refuse eager with KIVI).
- D-031 · 2026-12-08 · all · "추가로 기존 kivi kernel이 qwen2.5 에서 fake quant랑 차이가 좀 났거든? 커널쪽도 같이 건드려서 효율화 하셈 내기억으론 attn map 이 불안정해서 attn map 의 평균을 저장하면서 빼는 걸로 해결하려고 했었음"
  - PI reading: engineering experiment E-0048 on the KIVI packed kernels (quant/kivi_utils: csrc, gemv.py, matmul.py, new_pack.py) in search_tf5: find why packed decode differs from fake-quant decode on Qwen2.5 (the user's memory: unstable attention map; their attempted fix stored and subtracted the attention-map mean), make packed decode match fake quant within a stated tolerance on Qwen2.5 / Qwen3 / Llama, and make it faster (sm_120 and sm_89 builds), measured.
- D-032 · 2026-12-08 · all · "그니까 packing과 kernel 을 가능하면 구현해봐"
  - PI reading: E-0048's deliverable is a working implementation of KV packing and the packed-decode kernel on the new stack (sm_89 and sm_120), not only a diagnosis; where the existing kernel cannot be fixed, write a new one (e.g. Triton or CUDA with max-subtracted fp32 softmax). The next E-0048 brief carries this.
- D-033 · 2026-12-08 · all · "gs14가 l40s 인데 커널 테스트 같은거만 gpu 자리나면 쓰셈 기본적으로는 gs15 위주로"
  - PI reading: gs15 is the default ssh GPU server; gs14 (8x L40S) only for kernel tests (E-0048-type unit / parity / speed tests), on GPUs free at launch. Supersedes the "gs14 not ours" line of site_notes for kernel tests only.
- D-034 · 2026-12-08 · all · "고쳐야지 당연히"
  - PI reading (reply to the defect reports): fix the pre-existing defects instead of keeping 4.x parity: Q-004 (packed GEMV decode adds the 0/1 mask, padded keys get attention) and Q-006 (old-stack Qwen3 ROPE_YARN=4 runs factor 1.25), and the packed-vs-fake divergence (E-0048). Fixed first in search_tf5 (the new stack, D-027); search/ is patched only when no job uses it, and numbers made with the defects are marked in the records.
- D-035 · 2026-12-09 · PI · "매시간 github 업데이트"
  - PI reading (answers Q-008 with option a): every hourly check pushes the project records (rloop/, per .gitignore: no packet copies, raw arrays or panels) to branch rloop-records of github.com/dlwns147/actquant with tools/push_records.sh (private index; main, the user's working tree and index untouched). Supersedes D-011's "commit only when asked" for these records only.
- D-036 · 2026-12-09 · all · "돌려도 됨" (reply to: check packed vs fake quant on the evaluation metrics: JSD, task accuracy, ranking of configurations)
  - PI reading: run engineering check E-0051 on gs15.
- D-037 · 2026-12-09 · all · "2 3 4 비트를 확인하셈 pruning 도 가능하면 넣어서 하고"
  - PI reading: E-0051 covers K/V 2, 3 and 4 bits (3-bit packed as E-0048 / quant/kivi_utils supports it, else implemented or recorded as missing) and ThinK pruning where packed supports it (K-channel pruning; V pruning only where packed can run), in both modes.
- D-038 · 2026-12-09 · all · "3비트 패킹 hqq 참고해서 구현하면 안되나?"
  - PI reading: implement packed 3-bit KV with HQQ's 3-bit bitpacking as the reference (/login2-data/leesangjun/SJ/hqq/hqq/core/bitpack.py pack_3bit_32 / unpack_3bit_32: 10 3-bit values per int32), in E-0051's new files, with a decode kernel that reads that layout.
- D-039 · 2026-12-09 · all · "그냥 컨테이너 하나만 쓰면 되잖아 왜"
  - PI reading: on gs15 use ONE persistent container of ours (aqrl_main, image actquant:tf5-gs15, all GPUs visible); every run is a process inside it (docker exec, CUDA_VISIBLE_DEVICES = the free GPUs picked at launch, its own log with START / EXIT stamps, pid recorded). tools/gs15 run / status / clean change accordingly (E-0052); running containers are left to finish.
- D-040 · 2026-12-09 · all · "slurm 이 점검이라 gs15 에서 진행할거임 정리 해봐" + "slurm 이 점검이라 gs15 aqrl_main docker 에서 진행할거임 정리 해봐"
  - PI reading: while Slurm is in maintenance all work runs on gs15 inside the single container aqrl_main (D-039, E-0052) (gs14 only for L40S kernel / parity tests, D-033): the 19 pending Slurm jobs were cancelled (never started); E-0044 moves to the tf5 stack on gs15; E-0038's remaining steps re-measure both arms on gs15 (one platform for the whole contrast); E-0045's L40S FA2 reference runs on gs14.
- D-041 · 2026-12-09 · all · "docker container 만들라고 글고 왜 아직도 작업마다 도커 처만들고 있는데" + "docker 에 /NAS 랑 /SSD 연결 하라고"
  - PI reading: aqrl_main is THE container on gs15 and mounts /NAS:/NAS and /SSD:/SSD (rw); recreated by the PI 12-09 03:0x with these mounts (same image, --gpus all, --ipc=host, restart unless-stopped); no per-run containers (E-0052 switches run.sh).
- D-042 · 2026-12-09 · all · "/SSD/actquant_rloop 도 지우셈"
  - PI reading: remove gs15 /SSD/actquant_rloop entirely, but only after the runs that live in it end (E-0050 shards, E-0051, E-0044 / E-0052 executors) and their results are pulled; models come from /SSD/huggingface (Qwen3-8B, Llama-3.1-8B-Instruct there) or /NAS; new work dirs go under /NAS/SJ/actquant (D-041 mounts). No new files under /SSD/actquant_rloop from now on.
- D-043 · 2026-12-09 · all · "그니까 뭘 복사하고있었는데? 모델 같은 거는 SSD 에 받으라고"
  - PI reading: models and other large downloads live on gs15 /SSD (keep /SSD/actquant_rloop/models; download new ones there), never on /NAS; /NAS holds only code and records (git clones). Narrows D-042: after the runs end, delete /SSD/actquant_rloop's experiment folders and assets, keep models/.
- D-044 · 2026-12-09 · all · "다음부턴 컨테이너 만들떄 is sandbox 설정하셈 bypasspermission 쓰게"
  - PI reading: every container we create gets `-e IS_SANDBOX=1` (so Claude Code can run with bypassPermissions as root inside it); aqrl_main as created 12-09 lacks it: recreated 12-09 04:3x by the PI with IS_SANDBOX=1 from the committed image actquant:tf5-gs15-main (the old container's installs — git, /root/.claude, /root/.codex — preserved via docker commit).

- D-041 · 2026-12-09 · all · "slrum 에서 진행되던 @/NAS/SJ/actquant/search 를 여기서 진행, 1시간마다 진행상황 확인 및 템플릿 업데이트"
  - PI reading: the PI moves to the gs15 container 5db169831d83 (site gs15-nas: /NAS mounted, tf5 stack in the container, local GPUs, no docker / Slurm / ssh key); runs are local processes on free GPUs; hourly check + kit (template) update continue from here; E-0052 (aqrl_main tooling) is superseded by this venue.

- D-045 · 2026-12-09 · all · "NAS 가 불안정하니 천천히 진행" + "최대한 빨리 진행해"
  - PI reading: records and tf5 code live on the gs15 local SSD (/SSD/actquant_rloop/work/{rloop,search_tf5}, git clones; pushed hourly); /NAS is not written in bulk.
- D-046 · 2026-12-09 · PI · "GPU 많으니까 기존 제안되거나 새로운 gap idea 등 제안해서 테스트 해 목표가 뭔지 알지?"
  - PI reading: idle gs15 GPUs -> a scout batch now (new input: E-0050 scored, new areas: search algorithms, sensitivity / rate-distortion, length dependence / T-3) and the idea board; candidates still pass the value gate; goal = CHARTER §1 (beat knapsack AND grid at equal memory).

- D-047 · 2026-12-09 · all · "slurm 에서 진행하던 @/SSD/actquant/rloop 을 여기서 진행, 1시간 마다 progress 확인 및 템플릿 업데이트 확인, 기존 아이디어, gap 등 을 참고하고 새로운 걸 제안하여 GPU 놀리지 말고 계속 테스트 할것"
  - PI reading: /SSD/actquant -> /SSD/actquant_rloop/work (symlink, same checkout); continue in this container (163f1ef530de, Cursor session); hourly check + kit pull; idle GPUs are filled by the idle order (locked runs, adopted PoCs, gate of the prGv batch + old ideas/gaps, new batches) — candidates still pass the value gate.

- D-049 · 2026-12-09 · PI · "1시간 체커 말고도 GPU 체크 나 결과 체크도 해야지"
  - PI reading: besides the hourly check, the armed wait also watches GPUs and results: probe process/site_status.gs15-nas.sh reports every free GPU as an idle lane (wake after 10 min, kit.json watch.idle_min 10); call / run ends and stalls wake at once (watch.py); waits are armed to the next half hour, so a check (GPUs, runs, results) happens at least every 30 min; the full hourly check (kit pull, history, push) stays hourly.

- D-050 · 2026-12-09 · PI · "한글로 작성해 그리고 지금 프로젝트 목표가 뭐지?"
  - PI reading: replies to the user are written in Korean from now on (records and briefs stay as they are).

- D-051 · 2026-12-09 · all · "모델은 /SSD/huggingface 에 받으라고"
  - PI reading: every model download goes to /SSD/huggingface/<org>/<name> (shared HF folder; supersedes the "/SSD/huggingface read only" note and D-043's /SSD/actquant_rloop/models); Qwen3.5-2B moved there 12-09. Our copies in /SSD/actquant_rloop/models (Qwen3-8B = duplicate of /SSD/huggingface/Qwen/Qwen3-8B; Qwen3.5-4B; Llama-3.1-8B-Instruct) move / go once the runs that read them end.

- D-052 · 2026-12-09 · PI · "근데왜 내 대답을 기다리는 거임?"
  - PI reading: do not hold work for the user's answer. Open questions (Q-xxx) are decided by the PI with the best-supported default, recorded with the reason, and the work proceeds; the user can overrule later. Only blocking human decisions named in CHARTER (pivots, caps) still wait.

## Retired
- D-053 · 2026-12-10 · all · "일단 입력이 많은거랑 출력이 많은거 둘다 고려해야 할거 같은데 출력이 많은 거는 빠르게 할 방법이 없나?" + "생성을 줄이는 건 좀 아닌거같은데"
  - meaning: evaluation must keep real free-running generation (no teacher-forced / truncated proxy as the evaluation); speed comes from the engine (vLLM fake-quant path, packed kernels, batching). Both long input and long output are in scope.
- D-054 · 2026-12-10 · all · "아니 말했잖아 dense 쪽은 vllm 을 못쓴다고 우리 단계에서 이걸 해결 못하냐고" + "일단 진행해봐"
  - meaning: make our own HF / KIVI-packed engine batch-invariant (fixed split in packed attention, pad-free quantization, batch-invariant GEMM / norm / softmax), verified bitwise batch 1 vs N; dense evaluation then runs batched in our engine.
- D-055 · 2026-12-10 · all · "패킹 커널 적용한거라 생각하셈 dense 는 이제 packing kernel 반드시 적용할거임"
  - meaning: dense evaluation from now on runs the KIVI packed KV kernel (real packed cache, not fake quant); cost and batch estimates assume packing. Engine needs: batch, variable lengths, per-layer bits, batch invariance (E-0093), parity with fake quant (E-0048/E-0051 bit-exact at batch 1).
- D-056 · 2026-12-10 · all · "메모리는 딱 안맞춰도 됨 대충 작은 오차는 반영해도 됨"
  - acted on: equal-memory comparisons allow a small tolerance (fixed per prereg: a pick within +1% of its tier counts as at the tier; the overshoot is reported). E-0094 tiers use it; E-0089 knap/grid low-tier picks (+0.18% / +0.16%) are within it, so their low-tier numbers stand (Q-025 revised).
- D-057 · 2026-12-10 · all · "일단 KIVI 2 3 4 가 그럼 dense 및 hybrid kv 캐시 방법으로 쓰는 거지 그럼"
  - meaning: the KV codec stays KIVI at 2 / 3 / 4 bits for dense and hybrid (after a discussion of newer methods: rotation is hardware-costly; NVFP4 + offline scale folding is the later robustness check). Dense packed (3-bit pending E-0093 s6); hybrid fake until a hybrid packed path exists.
- D-058 · 2026-12-10 · all · "그럼 KV 는 KIVI 2 3 4 + hardmard 로 설정하자"
  - meaning: KV codec for dense AND hybrid = KIVI at 2 / 3 / 4 bits on a Hadamard-rotated head_dim basis (K and V; V folded into W_v / W_o, K and Q rotated after RoPE; packed storage keeps rotated K / V). Dense engines already do this; hybrid must add it (E-0093 step 8). Hybrid results without rotation (E-0084, E-0087, E-0090) are a no-rotation reference, not the final setting.
- D-059 · 2026-12-10 · all · "hybrid 모델 weight quant 는 아직도 AWQ (원본) GPTQ 쓰나? 앞으로 AWQ 는 우리의 actquant 식 AWQ asym clipping 을 말하는 거임"
  - meaning (clarified by the user 12-10: "정확히는 우리의 방법에서 AWQ는 이거만 지칭하는 거임 베이스라인은 따로 명시적으로 함"): inside OUR method / configs, "AWQ" = only the actquant AWQ recipe with asymmetric clipping (q/k unclipped), for dense and hybrid. Baselines (upstream AWQ, AWQ-only, GPTQ, ...) are allowed but always named explicitly as such, never just "AWQ". Supersedes Q-020 / Q-021 for new runs: hybrid W4 switches from AWQ-only to actquant clip (E-0086 measured clip -.097 [-.143,-.050] on 4B GSM8K think 16K; told the user). The w4-awqclipstd build was deleted 12-10 (disk): rebuild before the next hybrid run.
- D-060 · 2026-12-10 · all · "프루닝 지원하게 하면 되잖아"
  - meaning: the packed dense engine must support the project search space as is: ThinK K / V channel pruning per layer and KIVI groups 32 / 64 / 128, so the frozen knap / grid picks (E-0062 knap7, E-0023 grid344) and the E-0089 space run packed. Q-030 revised: E-0091 runs the original picks packed once supported; E-0094 keeps the E-0089 space incl. pruning (pruning options priced by the same score).
- D-057 · 2026-12-10 · PI · "huggingface/Qwen/Qwen2.5-72B-Instruct huggingface/models/Tongyi-DeepResearch-30B-A3B huggingface/models (이건 확인해보고) 지워도 됨"
  - acted on: both deleted 12-10 (~193G freed, /SSD 97% -> 91%); huggingface/models held only Tongyi, removed. Note: search_tf5 key-token evaluator default was Qwen2.5-72B-Instruct; existing key_token/ outputs are kept, a new key-token run needs another evaluator or a re-download.
- D-007 — moved to CHARTER 2a (12-08, kit fc5011e)
- D-014 — moved to CHARTER 2a (12-08, kit fc5011e)
- D-024 — moved to CHARTER 2a (12-08, kit fc5011e)
- engine-era 12-02 E-0001 implementation fixes, 12-02 CPU-only `rloop job` route, 12-03 E-0001 stop, 12-03 06:45 E-0002/E-0009 accepted failed + T08 stop, 12-04 14:00 E-0034 re-audit, 12-04 15:05 E-0027 failed + T14 low — experiment-specific, those experiments are closed (archive/engine/process/directives_engine.md).
- engine-era 12-03 02:30 (2) / 03:45 / 12-04 08:15 breadth rules ("at least three / four competing metrics or methods per answer, split into threads, up to 3 PoCs per synthesis") — superseded by D-001 (the kit: scouts + value gate, no quota, idle lanes filled). Their aim (new search METRICS / METHODS over the W/KV/pruning space, theory-derived) is in CHARTER §1-2.
- D-061 · 2026-12-10 · all · "hqq는 3비트 패킹을 잘 처리하지 않았나? 관련해서 3비트 패킹 잘한 거를 좀 찾아봐"
- D-062 · 2026-12-11 · PI · "cluster 로 다시 옮기게 정리좀해봐" — prepare the move of the PI back to the cluster site (gsai-login-2, Slurm); runs on gs15 keep going and are checked / collected from there.
- D-063 · 2026-12-11 · PI · "PI를 이제 정지해" — the gs15 PI session stops (no more wakes or launches); running gs15 jobs keep going; the next PI (cluster, D-062) resumes from process/handover_gs15_to_cluster.md.
- D-064 · 2026-12-11 · all · "계속 진행하고 GS15 를 우선적으로 사용하고 A100-80GB, H200, H200 zt, B200, RTXPro6000 등을 위주로 사용하고 필요하면 50GB급 사용" — compute order: gs15 first; Slurm partitions A100-80GB / H200 / H200-ZT / B200 / RTXPro6000 next; ~48 GB cards (L40S, RTX6000ADA, A6000) only when needed.
- D-065 · 2026-12-11 · all · "flash-linear-attention 이거 설치해도 됨" — install flash-linear-attention (and causal-conv1d) for the hybrid GDN layers; runs inside a locked experiment keep the kernel path its existing rows used (no mixing within one comparison); new experiments use fla once exec_6 shows it matches the reference within tolerance.
- D-066 · 2026-12-11 · all · "벤치마크도 수학만 보는게 아니라 다양하게 보자고 했었는데? dense 의 경우 긴 입력 / 긴 출력 나눠서 봐야 하고" — the benchmark suite is not MATH only: per model, long-input and long-output tasks are chosen and reported separately (dense especially); E-0099 screens them.
- D-067 · 2026-12-11 · all · "긴출력은 수학을 포함해서 골라보고, 긴입력을 추천해봐" — long output includes MATH (PI pick: MATH, LiveCodeBench v6, ZebraLogic, countdown 8k, travel_planning 8k, path_traversal 2k); long input recommended: html_to_tsv 2k, LongBench v2 CoT, RULER-hard 32K.
- D-068 · 2026-12-11 · all · "긴 입력을 LongBenchv2 랑 RULER hard로 일단 해보자" — E-0099 long input = LongBench v2 (CoT) + RULER hard (32K) only; html_to_tsv 2k dropped for now.
- D-069 · 2026-12-11 · all · "일단 그렇게 3개하고, 긴 출력은 실행 시간 까지 고려해서 다양한 범위로 제안해봐" — E-0099 long input = LongBench v2 CoT + RULER-hard 32K + HELMET judge-free (RAG, re-rank, ICL, LongQA) 32K; long output proposed by output-length tier with run time.
- D-070 · 2026-12-11 · all · "batch 는 반드시 최대한 맞춰서 빠르게 실험 결과 얻을 거임" — read as: run every generation at the largest batch the GPU memory allows (speed first); the engines are batch-invariant (E-0093), so arms need not share B; keep the same generation cap / buffer length (Tmax) across arms of a comparison until exec_6 of E-0098 explains the B2-vs-B192 split.
- D-071 · 2026-12-11 · all · "이부분 테스트 해봐" — test whether KV vs state allocation should depend on sequence length (E-0100 feasibility: cost per GiB of demoting running state vs old KV at t = 2K / 8K / 16K).
- D-072 · 2026-12-12 · all · "적용하고 다시 다 재는게 더 빠르지 않음?" — speed up the hybrid packed engine first (fixed larger row count, packed W4 GEMM, CUDA graph, fused state codec), then re-run all E-0098 rows on that one engine; exec_9 chains keep running until the new engine passes acceptance.
- D-073 · 2026-12-12 · all · "3은 중요하니까 좀 빨리 시작하셈 이거에 대한 PoC 가 중요하다고" — E-0100 (hybrid KV vs state cost per byte by length) is the priority PoC: revision 3 (whole-run arms by length bin) reviewed and built in parallel, launched at lock on gs15 first.
- D-074 · 2026-12-12 · all · "왜 빠르게 실험 돌릴수 있는데 그걸 계속 반영하지 않는 거지?" — run experiments as soon as the code and smoke are ready; reviews / gates run in parallel and their fixes go into the analysis or the next run, never block idle GPUs; use the fastest accepted engine for every new run.
- D-075 · 2026-12-12 · all · "왜 계속 벤치마크나 베이스라인에 집중하냐고 PoC에 집중해야지" (+ "한글로 쓰라고") — GPUs go to PoCs first (E-0100, termination-method PoCs PI-20 / PI-21); baseline table (E-0098 reruns) and benchmark screen (E-0099) only on leftover GPUs; replies in Korean.
- D-076 · 2026-12-12 · all · "밤동안 그럼 3에 대해 PoC 집중해서 해봐 4는 gap 이 뭔지 정확히 파악하고 그에 따라서 진행할거를 진행하고" + "3을 하고 필요에 따라 1 2를 진행해" — overnight: E-0100 PoC gets the GPUs (gs15 first, Slurm RTXPro6000); topic 4: literature survey of the exact gap first (scouts/261212-0441-survey-termination), PoCs E-0102 / E-0103 paused until then; E-0098 (baseline) and E-0099 (benchmark screen) only when E-0100 needs them (the fast engine, exec_10, is kept: E-0100 uses it).
- D-077 · 2026-12-12 · all · "항상 패킹과 커널, 배치 등을 사용해서 최대한 실험을 빠르게 하는게 가장 중요하다고해 물론 커널, 패킹 등이 정확도를 보장 하는 걸 전제로 말하는 거임" — every run uses the fastest accepted path: packed storage + fused kernels + the largest batch that fits (+ CUDA graph); acceptance first (stored == oracle, B1 vs max-B and Tmax token-identical, accuracy-equivalent to the reference); speed is part of every executor brief and of process/site_notes.md.
- D-078 · 2026-12-12 · all · "실험 결과 보고 필요하면 Gap 과 PoC 더 진행하고 또는 KV 동적 할당에 대한 Gap 찾고 PoC 해도 됨" — after E-0100 results, continue gaps / PoCs as needed; a gap search on dynamic KV allocation (R: D-078) and its PoCs are authorised.
- D-079 · 2026-12-12 · all · "최대한 성능 보장한채로 실험 시간을 줄일 방법을 찾으라고" — cut wall time with results guaranteed: speed-ups must keep generated tokens bitwise identical to the accepted engine (engine98g), so new and old rows mix; experiments sharded so each job fits one fixed-row slice (E-0098 exec_12).
- D-080 · 2026-12-12 · all · "0.013% 다르면 걍해도 되잖아" — adopt the cached-bf16 W4 GEMM (w4c, ~5x faster GEMM; 0.013% of GEMM output values differ from engine98g) as the engine for NEW experiments, after its own acceptance at a fixed row count (stored == oracle, B1 vs max-B / Tmax / graph token identity WITHIN w4c); rows from w4c and engine98g are not mixed inside one comparison.
- D-081 · 2026-12-12 · all · "차이가 미세하게 나도 되니까 적당히 보장만 하고 최대한 실험 빠르게 하는 걸 진행하라고" — speed first; bitwise identity is NOT required: an engine change is accepted when (a) stored values match the codec oracle, (b) logits vs the reference engine differ only slightly (report max / mean |dlogit|, top-1 agreement), (c) accuracy on a 100-item smoke is within noise of the reference; then every new experiment runs on the fastest accepted engine.
- D-082 · 2026-12-12 · all · "빨라지면 실험을 걍 다시 해도 되니까말야" — once the fast engine (engine98i) is accepted, rerun every needed experiment on it from scratch (E-0100 all arms incl. low-bit combos, E-0098 KV rows) instead of mixing engines.
- D-083 (PI under D-079 / D-081, user "더 빠르게 하는 방법 없나?") · 2026-12-12 · all · widen the GPU pool: an experiment may run on B200 / H200 when ALL its arms run on that one GPU type and engine98i passes its acceptance there (x13-acc-B200 / -H200); continuous batching on 200-item jobs instead of 100-item shards; MF 256 if faster.
