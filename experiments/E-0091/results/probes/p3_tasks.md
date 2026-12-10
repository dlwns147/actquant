# E-0091 probe p3: task-set lengths (CPU only, 0 GPU-h)

Tokenizer: Qwen3-8B (/SSD/huggingface/Qwen/Qwen3-8B), `add_special_tokens=False`, raw prompt text, **no chat-template overhead** (add ~20 tokens).
Code: code/p3_dl.py, p3_stats.py, p3_stats2.py, p3_stats3.py (stats2/3 are the continuation after a crash); raw numbers: results/probes/p3_stats.json is NOT written (first script crashed on LooGLE keys after printing; its printed values are copied below), p3_stats3.json, plus the logs in the call.
Dist = min / p10 / median / p90 / max tokens. "Out" = reference/gold output tokens where the dataset has one. Official gen length = the benchmark's own default.
Not measured here: any model's generated length (no model run). Nothing about Qwen3 thinking lengths was fetched in this session: "unknown" means exactly that.

## A. Long input (want 16K-64K in, 200-2K out)
| task | n | input dist | out (gold) dist | >=16K / >=32K | scorer | judge | official gen length | source |
|---|---|---|---|---|---|---|---|---|
| LongProc html_to_tsv 0.5k | 100 | 1.8K/3.5K/11.4K/22.2K/64.5K | 305/395/513/714/902 | 20 / 5 | row-F1 (rule-based) | no | 1024 | github.com/princeton-pli/LongProc example_usage.py |
| LongProc html_to_tsv **2k** | 189 | 5.4K/8.3K/20.2K/40.4K/80.9K | 436/673/1587/2330/3984 | **116 / 34** | row-F1 | no | 3072 | same |
| LongProc html_to_tsv 8k | 120 | 9.3K/19.1K/33.1K/71.6K/90.7K | 1719/2460/4001/6583/8512 | 112 / 60 | row-F1 | no | 9216 | same |
| LongBench v1 gov_report | 200 | 2.0K/4.2K/8.9K/18.2K/52.5K | 196/505/737/928/1666 | 27 / 3 | ROUGE-L | no | 512 | github.com/THUDM/LongBench config/dataset2maxlen.json |
| LongBench v1 qmsum | 200 | 2.6K/6.6K/13.0K/25.5K/30.4K | 24/42/76/125/199 | 52 / 0 | ROUGE-L | no | 512 | same |
| LongBench v1 multi_news | 200 | 0.1K/0.9K/2.1K/4.7K/14.3K | 83/174/285/397/770 | 0 / 0 | ROUGE-L | no | 512 | same |
| LongBench v2 (all, MC) | 503 | 10.0K/19.4K/99K/520K/4.2M (len label: 180 short, 215 medium, 108 long) | A-D letter; CoT setting = free reasoning then letter | 474 / 387 | exact match on letter | no | direct 128; CoT pass 1024 (reasoning) + 128 answer | github.com/THUDM/LongBench pred.py (`max_new_tokens=1024` / `128`). Qwen3 thinking length: unknown |
| LooGLE summarization | 516 | 12.2K/14.5K/17.7K/29.2K/287K | 34/145/247/375/642 (arXiv abstract) | 345 / 34 | BLEU/ROUGE/BERTScore, or GPT-4 judge | optional (GPT4 score is the paper's main metric) | not fetched (unknown) | HF bigai-nlco/LooGLE data/summarization.jsonl |
| LooGLE longdep_qa | 1101 | 13.6K/15.0K/33.2K/45.0K/83.1K | 1/2/7/36/325 (the HF file is multiple choice: answer is an option index) | 943 / 561 | exact match | no (as in this file) | not fetched | HF bigai-nlco/LooGLE data/longdep_qa.jsonl |
| HELMET InfBench En.Sum | 100 cap | by construction about the setting (128K config; 32K/64K via input_max_length) - NOT measured: the data is an 8.9-11.3 GB tarball, not downloaded | InfBench gold summaries, not measured | by construction | ROUGE + GPT-4o judge (HELMET "model-based") | **yes, cost** | 1200 | github.com/princeton-nlp/HELMET configs/summ.yaml |
| HELMET Multi-LexSum | 100 cap | same, not measured | not measured | by construction | same | **yes** | 400 | same |
| HELMET ALCE ASQA / QAMPARI (cite) | 100 cap | same, not measured | answers with citations | by construction | EM recall + citation precision/recall (NLI model TRUE, a local 11B-model cost) | NLI model, not an API judge | 300 | configs/cite.yaml |

## B. Long output (want spread ~2K, ~5K, ~8K, ~12K+)
| task | n | input dist | out (gold) dist | scorer | judge | official gen length | source |
|---|---|---|---|---|---|---|---|
| LongProc pseudo_to_code 0.5k | 199 | 0.2K/0.3K/0.3K/0.5K/1.3K | 24/71/145/272/1287 | code run on testcases | no | 1024 | LongProc example_usage.py |
| LongProc pseudo_to_code 2k | 200 | 0.4K/0.6K/0.7K/1.0K/3.2K | 210/330/481/728/3754 | testcases | no | 3072 | same |
| LongProc path_traversal 0.5k | 200 | 1.6K (flat 1.58-1.70K) | 257/272/377/450/465 | exact path | no | 1024 | same |
| LongProc path_traversal 2k | 200 | 4.6K | 1098/1126/1378/1826/1889 | exact | no | 3072 | same |
| LongProc path_traversal 8k | 200 | 12.7K | 3377/3418/4444/5481/5556 | exact | no | 9216 | same |
| LongProc tom_tracking 0.5k / 2k / 8k | 200 each | 2.1K / 2.5K / 4.3K | med 557 / 2054 / 8249 (max 10183) | exact/step match | no | 1024 / 3072 / 9216 | same |
| LongProc countdown 0.5k / 2k / 8k | 200 each | 6.5K (identical prompt) | med 552 / 2172 / 7704 (p90 9055, max 9680) | solver check | no | 1024 / 3072 / 9216 | same |
| LongProc travel_planning 2k | 769 | 5.9K-6.2K | 671/739/1283/1891/2122 | constraint check | no | 3072 | same |
| LongProc travel_planning 8k | 239 | 6.0K-6.3K | 4180/4365/5221/7298/8423 | constraint check | no | 9216 | same |
| LongWriter-bench (LongBench-Write) | 120 | 9/16/46/236/684 | requested length in words, 100-20000: <=1000 w: 61, 1200-3000 w: 40, 4000-7000 w: 15, >=8000 w: 12 (10000: 6, 12000: 1, 15000: 2, 20000: 1) | length score S_l + quality score S_q | **yes (GPT-4o, cost)** | not fetched | github.com/THUDM/LongWriter evaluation/longbench_write.jsonl |
| HelloBench | 647 (open QA 200, chat 147, heuristic 123, summ 100, completion 77) | 12/44/110/4.7K/7.8K | none | checklist | **yes (GPT-4o)** | not fetched | HF Quehry/HelloBench |
| LongGenBench | not downloaded (could not confirm the repo id within the cap) | | | | likely rule-based on multi-question completion | not fetched | unknown |
| LiveCodeBench (v6 increment file only: 175 problems, 2025-01-04..2025-04-06; v5 window needs the 557 MB test5 file, not downloaded) | 175 | 0.13K/0.25K/0.43K/0.79K/1.6K | none (tests only) | pass@1 on hidden tests (code run) | no | not fetched; reasoning models use 32K+ in practice; Qwen3 length unknown | HF livecodebench/code_generation_lite |
| ZebraLogic grid mode | 1000 (25 sizes x 40; 2x2 ... 6x6) | 95/144/270/530/757 | solution table 55/71/116/177/205 (the answer is short; the reasoning is the long part) | exact cell match | no | not fetched (the ZeroEval harness could not be read); reasoning length by grid size: unknown, expected to rise with size | HF allenai/ZebraLogicBench |
| AIME 2024 | 30 | 47/53/89/153/393 | ref solution 259/487/1365/3118/4154 (a human solution, not a reasoning trace) | integer match | no | unknown | HF HuggingFaceH4/aime_2024 |
| AIME 2025 (I+II) | 30 | 31/54/98/221/253 | none | integer match | no | unknown | HF opencompass/AIME2025 |
| MATH-500 | 500 | 8/22/50/141/791 | ref solution 18/63/165/468/1389 | answer match | no | unknown | HF HuggingFaceH4/math-500 |
| GPQA-diamond | 198 (published count; gated, not downloaded) | short (multiple choice) | none | letter match | no | unknown | HF Idavidrein/gpqa (gated) |

## Note (which task fits which want)
1. **Long input + some output (16K-64K in, 0.2-2K out): LongProc html_to_tsv 2k fits best**: 116 of 189 items are >= 16K input, 34 >= 32K, p90 40K, gold output median 1.6K (p10 0.7K, p90 2.3K), rule-based scorer, no judge. html_to_tsv 8k has more long inputs (112 >= 16K) but gold outputs 1.7K-8.5K; 0.5k has only 20 items >= 16K.
2. LongBench v1 gov_report (27 items >= 16K, gold med 0.74K) is a fit in output size but has too few long items; qmsum has 52 long items but its gold is ~76 tokens (does not fit); multi_news has none >= 16K (does not fit). LooGLE summarization has 345 items >= 16K with ~250-token abstracts (fit for 16K-30K input, light output; GPT-4 judge is optional). LooGLE longdep_qa is multiple choice (median 7 gold tokens) and does not fit the output want. LongBench v2 is long input (474 >= 16K) but its median is 99K, so only about the lower quarter is 16K-64K; the CoT setting adds output, unknown length for Qwen3.
3. HELMET summ / cite: the true input length is set by the 32K / 64K settings (not measured here, tarball too big); summ gen length is 1200 (InfBench) / 400 (Multi-LexSum), cite 300; summ needs a GPT-4o judge for the main score (a cost), cite does not fit the output want (300).
4. **Long output spread without a judge**: LongProc gives nominal ~0.5K / 2K / 8K tiers whose gold medians are 0.4-0.6K / 1.3-2.2K / 4.4-8.2K (path_traversal 4.4K, travel_planning 5.2K, countdown 7.7K, tom_tracking 8.2K). Nothing in LongProc exceeds ~10K gold tokens; the official limits are 1024 / 3072 / 9216. All have input < 13K except html_to_tsv, so they cover the output side only.
5. **~12K+ outputs**: only LongWriter-bench (requested 10K-20K words for 10 of 120 prompts) and reasoning tasks (AIME, ZebraLogic large grids, GPQA, LiveCodeBench) can reach it, and for the reasoning tasks the generated length is unknown here (no source fetched, no model run): to be measured with the model, not assumed. LongWriter needs a GPT-4o judge (cost); AIME/MATH-500 problems are < 800 tokens of input and are output-only tasks; MATH-500 reference solutions are short and do not indicate thinking length.
6. Not usable as given / not checked: LongGenBench (repo not confirmed), HELMET token counts (tarball not downloaded), LiveCodeBench v5 window (only v6 increment fetched), GPQA (gated), official gen length of LongWriter / HelloBench / LooGLE / ZebraLogic / LiveCodeBench (not fetched).

Disk: downloads about 0.96 GB in /SSD/actquant_rloop/E-0091/p3dl (deleted after the table, see report.md Cleanup).
