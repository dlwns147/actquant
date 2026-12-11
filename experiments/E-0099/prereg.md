# E-0099 — benchmark suite beyond MATH: long-input and long-output tasks where the KV width matters at fixed W4, dense Qwen3-8B and hybrid Qwen3.5-4B (measurement, revision 2)

kind: measurement (task screen; no method claim). User 12-11 (D-066 / D-067 / D-068 / D-069): the suite is not MATH only;
long input and long output are chosen and reported separately per model; long output includes MATH, spread over output
lengths with run time considered; long input = LongBench v2 + RULER hard + HELMET judge-free tasks.
Revision 2 answers review_1 (7 blocking issues) with the probe facts of exec_1 / exec_2 (report.md, results/probes/).

- Id: E-0099
- Gap: every G-31 verdict so far is MATH thinking (short input, long output); no other task has been shown to separate
  KV widths at fixed W4 with a resolvable paired gap, and the long-input regime has only E-0091's descriptive cells.
- Parent: E-0087 (MATH kept), E-0091 (html_to_tsv 2k, countdown 8k cells), exec_1 / exec_2 probes of this experiment.
- Premises: E-0091 dense countdown 8k W4KV4 .333 vs W4KV2 .056 (n 72); E-0097 hybrid MATH 32K fp 85.2, uniform KV2 66.0;
  E-0098 A0 (W4 + bf16 KV) vs KV3 / KV2 on 400 MATH: about -3 / -12.5 points. exec_2: packed engines batch-invariant,
  token-identical across Tmax only after the softmax-length fix (applied to every engine used here, see Sanity).
- Strongest comparator: none (task screen); the arms are the uniform settings every later method must beat.
- Published reference numbers: per task, the benchmark's published FP number for the nearest model and setting
  (LongProc Fig. 3, LongBench v2 board, LiveCodeBench board, ZebraLogic board, HELMET tables), reported next to our FP
  row with the setting differences written out; not a reproduction criterion.
- Gate lines: none (user-requested measurement).
- Estimand (selection, review_1 #1): per (model, cell), the paired mean difference of the OFFICIAL per-item score
  (partial credit kept where the official scorer gives it; truncated outputs scored exactly as the official code does,
  manifest "truncated output" column) between W4+KIVI-4 and W4+KIVI-2: D(cell) = mean(s_B4 - s_B2), with a 95% interval
  from a bootstrap that resamples SOURCE DOCUMENTS (contests for LiveCodeBench, puzzles for ZebraLogic, documents for
  LongBench v2 / HELMET, generated instances for RULER / LongProc / MATH items) (review_1 #3, #4). FP and B3 rows are
  reported (capability, cap rate, B4 - B3, B3 - B2) and do not enter the selection.
- Hypothesis: long-output cells with exact rule scorers (countdown, travel, MATH, LiveCodeBench, ZebraLogic) have
  D > 0 resolvably; long-input cells separate less, through retrieval / copy failures.
- Rival mechanism: the B2 loss on long-output cells is termination only (cap / loop) with unchanged content; read by
  the paired decomposition below (review_1 #6), not by finished-only accuracy.
- Code change: small (scorer fixes; the Tmax fix in every engine; RULER scorer import fix; launch glue).
- Inputs: results/probes/manifest.{json,md} (seeded disjoint screen / judging splits by source document; items used by
  E-0087..E-0098 excluded; probe items removed from judging), results/probes/{throughput.md,throughput2.json,helmet.json,
  gold_tests.json,data_sources.json} (sha256 of every data file).
- Cells (screen split; n = min(100, screen pool); thinking where marked; caps per model so that prompt + cap fits the
  context and the measured Tmax, from the manifest):
  - Long output: MATH L3-5 (thinking, cap 32,768); LiveCodeBench v5+v6 (thinking, 32,768; split by contest);
    ZebraLogic 4x4-6x6 (thinking, 32,768); LongProc countdown 8k (cap 9,216; pool 120 -> screen 40); LongProc
    travel_planning 8k (9,216; screen 79). path_traversal 2k is dropped (FP 0/5 at its cap, exec_2 #6).
  - Long input: LongBench v2 official two-call CoT (reasoning 1,024 + answer 128; dense items whose template length +
    1,152 fits 40,960; hybrid up to 64K); RULER hard at 32K (multikey NIAH-3, variable tracking, cwe, qa_2); HELMET at
    32K: RAG (NQ, TriviaQA, HotpotQA, PopQA; substring EM), re-rank (MS MARCO, NDCG@10), ICL (TREC coarse / fine,
    Banking77, Clinic150; accuracy), LongQA (InfBench QA rougeL, InfBench MC accuracy). NLU and NarrativeQA are out
    (data unavailable offline, exec_2); html_to_tsv is out (D-068).
- Units: one item; clusters = source documents as above. Units per arm: n per cell above.
- Pairing: paired (same items, same per-item seeds; non-thinking cells greedy as the official harness, thinking cells
  the model's recommended sampler).
- Arms (per model): FP = BF16 weights + BF16 KV (+ fp32 state on the hybrid); B4 / B3 / B2 = W4 (dense: AWQ table
  recipe; hybrid: awqclipstd) + packed KIVI-4 / 3 / 2 with Hadamard (fp32 state on the hybrid). The progressive arm is
  removed (review_1 #7). All arms of one (model, cell) run in ONE job on one GPU type with the same Tmax; batch = the
  largest that fits per arm (D-070; engines batch-invariant).
- Scorer: official per-item scorers as wired in code/tasks99.py, lcb99.py, helmet99.py (gold tests in gold_tests.json:
  gold 1, empty 0); RULER string match after fixing the scorer import error seen in exec_2 (96 rows).
- Breakdown: cell, input-length bin, output-length bin, level / size / contest where present, and the paired
  decomposition of D into items both finished / only B4 finished / only B2 finished / both capped, with each group's
  contribution and failure types (loop, format, wrong copy, wrong answer).
- Recorded: per item generated text, token counts, cap position, per-token top-1 / top-2 margin, entropy, chosen
  log-prob (as E-0096), measured peak memory per job, GPU-s per item.
- Sanity test: (1) every scorer on gold outputs = its ceiling, empty = 0 (gold_tests.json, re-run after the fixes);
  (2) each engine: B1 vs max-B and short vs full Tmax token-identical on 8 items per model (the Tmax fix applied);
  (3) packed B4 / B2 stored K/V = fake-quant oracle on 2 items per model.
- Sample size: per cell, D's interval half-width from the paired per-item SD (clustered); for binary scores near a tie
  with discordance d at n = 100, 1.96 sqrt(d/100) = 8.8 points at d = .20, 6.2 at .10; partial-credit cells use their
  measured paired SD. Cells whose eligible screen pool is below 60 (countdown 40, LiveCodeBench / ZebraLogic by contest
  clusters) report an interval only and are KEPT only if the rule below holds anyway.
- Test: per cell, document-clustered paired bootstrap 95% CI (10k) of D; Holm across the cells of one model and regime.
- Selection rule (applied after all cells end): a cell is KEPT for the G-31 contests of a model when D's Holm-adjusted
  lower bound > m = 3 points (equality fails) AND FP cap rate <= 30% AND FP mean score > the cell's chance level + 10
  points. A cell whose B2 - B4 is resolved positive is reported as a reversal and not kept. Per model and regime the
  suite = the kept cells; an EMPTY regime is a result (review_1 #2): no fallback cell is forced in; the empty regime goes
  to the user as a redesign question (longer inputs / tighter tier / other tasks).
- Threshold basis: m = 3 points = the smallest KV-width effect a later method contest at n = 400 resolves (E-0098
  sample-size note); 30% cap = E-0087's exclusion level; chance + 10 keeps cells where FP can do the task.
- Budget: <= 64 GPU-h (exec_2 pricing at B 16 with thinking censored to 32,768: n = 100 on all cells about 52 GPU-h;
  max batch lowers it); executor $ cap 40. Order: long-input cells first (cheap), then long-output.
- Where: dense on Slurm `-p A100-80GB,H200 -q add_hpgpu` / `-p H200-ZT,H200-PCIe-ZT,B200-ZT -q zt` (one GPU type per
  job, recorded; dense LongBench v2 items above the A100 KV4 fit go to H200, exec_2 #4); hybrid on gs15 free GPUs and
  Slurm RTXPro6000 only.
- Actions: kept cells (+ their measured paired SD) become the suite of every later G-31 contest for that model, with
  the judging split held out; an empty regime -> user question; a cell with D resolved but FP cap > 30% -> reported as
  a cap-limited cell, not kept.
