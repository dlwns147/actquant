# E-0106 — length-resolved cost of KIVI g128 low-bit KV vs recurrent-state quantization on separate long-output and long-input suites (hybrid Qwen3.5-4B, W4)

kind: measurement (user 12-12 22:5x: "긴출력, 긴입력 벤치마크를 따로 골라서 길이별 kivi 저비트 g128, state 양자화를 적용했을 때의 분석";
D-066..D-069 suite, D-084 KV g128, D-077/D-081 fast packed engine). Supersedes E-0099's hybrid half (E-0099's harness,
manifests and scorers are reused; its dense half stays queued).

- Question: per task and per length bin (generated length for long-output cells, input length for long-input cells), what
  does each memory lever cost in official score per MB freed: KV4 -> KV3 -> KV2 (KIVI g128 + Hadamard, packed) vs
  state fp32 -> GGA+PW 5.78 b (strongest published long-generation state codec, frontier #2), and their combination?
- Model / weights: Qwen3.5-4B, W4 awqclipstd (fixed, G-31). Engine: engine98j (= engine98i with KV g128, E-0098 exec_14)
  once accepted; one GPU type per (cell) for all arms (RTXPro6000; B200 / H200 only under D-083).
- Arms (6): A0 = bf16 KV + fp32 state; K4 / K3 / K2 = KIVI g128 4 / 3 / 2 bit (K per channel groups of 128 tokens,
  V per token groups of 128 channels, Hadamard, recent tokens bf16 until their group completes) + fp32 state;
  S5 = K4 + GGA+PW state; K2S5 = K2 + GGA+PW state.
- Cells (E-0099 manifest screen split, n = min(100, pool), items used by E-0087..E-0100 excluded):
  - Long output (bin = A0's own generated length and the fp/A0 length of the same item; <4K, 4-8K, 8-16K, 16-32K, cap):
    LiveCodeBench v5+v6 (thinking, cap 32,768); ZebraLogic 4x4-6x6 (thinking, 32,768); LongProc countdown 8k (9,216);
    LongProc travel_planning 8k (9,216). MATH comes from E-0100's g128 re-measure (same arms) and is joined in the analysis.
  - Long input (bin = input length): RULER hard (multikey NIAH-3, variable tracking, cwe, qa_2) at 8K / 16K / 32K / 64K
    (50 generated instances per task and length); HELMET judge-free (RAG NQ/TriviaQA/HotpotQA/PopQA, re-rank MS MARCO,
    ICL TREC-coarse/fine, Banking77, Clinic150, LongQA InfBench QA/MC) at 16K / 32K / 64K; LongBench v2 official CoT
    (items <= 64K tokens, binned by their own length).
- Scorer: official per-item scorers as wired in E-0099 code (tasks99.py, lcb99.py, helmet99.py, RULER string match).
- Memory: measured bytes per sequence: KV payload + scales / zeros (g128) + bf16 recent window, state codes + PW queue,
  at each item's own final length (long output) or input length (long input); reported per arm and bin.
- Estimand: per (task, bin), paired mean score difference of each step (A0->K4, K4->K3, K3->K2, K4->S5, K2->K2S5, S5->K2S5)
  and that difference divided by the step's measured MB freed; bootstrap over source documents (E-0099 clusters).
- Breakdown: task, length bin, failure type (cap / loop / wrong / format / retrieval miss), output length shift vs A0.
- Hypothesis (from E-0100): long output: state step cheaper per MB below ~8K, KV step cheaper above ~16K; long input:
  the state step costs little at every input length (state bytes fixed, prompt read once) while KV2 costs grow with
  input length through retrieval misses.
- Rival: the long-input cost of state quantization grows with input length too (state carries the prompt summary for
  the 24 GDN layers), so the KV-vs-state order is the same for input and output length.
- Sanity: scorer gold / empty tests (E-0099 gold_tests3.json); packed g128 KV == fake g128 oracle (exec_14); S5 state ==
  codec oracle (x13); A0 vs E-0099 hybrid fp probe rows on the same items.
- Cost: from E-0099 throughput (hybrid RTXPro6000 li ~0.75 s/step B16 at 32K, lo_think 0.04-0.06 s/step) and engine98i
  speed-ups; the executor reports the projection before launching all cells and launches long-output cells and
  RULER first.
