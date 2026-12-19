# E-0168: do growth-bounded or whole-plan-replay state allocations beat the Eq. 8 DP and the GGA+PW rule at 7 MB?

status: failed
reason: p1 call checked inputs only (all present on gs15/repo, GPUs 0-7 free); the codec build, plans, locks and scoring were not started. See results/probes/p1.md for the ordered next steps.

## Calls
- 2026-12-19 p1: read-only input check on login node and gs15; wrote results/probes/p1.md and this status line. No GPU, no jobs, no other files changed.

## p3
status: probed (plans, controls, manifests, forecasts locked; no verdict item scored, no accuracy read). Details: `results/probes/p3.md`; lock: `results/lock/LOCK.sha256.json`.
- A1 (growth-bounded DP, 23 of 24 traces): 14 heads differ from DB7, five width-2 heads lifted; differs from its sham. B1: one exchange won in round 1, no winner in round 2; B1 = DB7 + 2 heads. Forecast orders frozen (Eq. 8, A1 feasibility, B1 replay).
- Teacher: original bf16 Qwen3.5-4B (no KV/state quantization); self-distance 0, W4+fp32+K3 cell 0.0132, DB7 0.0202.
- Deviations: trace 0 missing, B1 prefixes WikiText, 2 B1 rounds. About 3.7 GPU-h. GPUs 2-7 released.
- Calls: 2026-12-19 p3: built drift/A1/sham/B1/lock; files: code/{drift168,a1_168,mkstreams168,mkwt168,mkman168,p3_*,lock168,analysis168,p1_mod,gs}.*, results/lock/, results/data/, results/probes/p3.md.

## p2
status: probed (scoring path built and qualified; nothing scored). Details: `results/probes/p2.md`.
- Reference-codec execution in the E-0163 engine: `E168_QUOT=1` (IEEE quotients, `fd=0 dx=0`, `rc=0`) + `E168_REFFIT=1` (prompt-end encode = `ref163.fit_parts`; the E-0163 engine used the torch fit there). Parity against `ref163.py` on non-verdict inputs (DB7, G7 incl. 32 fp16 pivots; prompt end, 72-step transition from real chunk-path states, 2,048-step chain, queue): **0 unexplained in every width and phase**; the recorded case (item 30945, layer 5, step 11, head 19) is now equal. Pivot differences (9,302 of 107 M, all one fp16 ulp) are within 5.2 operand-scaled fp32 ulps of a rounding midpoint.
- Measured (512 non-verdict items, MF 512, one GPU): DB7 3,996 tok/s, G7 4,679 tok/s, device peak 91.5 / 91.3 GiB; deployment line 6,000 tok/s not reached (not a trial condition). Projection for the five plans: about 15.9 GPU-h scoring (MATH+Zebra about 13, RULER-hard about 3.0), under the 64 GPU-h cap. This call: 2.65 GPU-h of 3.
- Launcher `code/queue168.sh` + `serve168.sh` + `run168.py` + `score168.py`; smoke on 1 non-verdict item per task for DB7, G7, d; scorer known-answer test passes. `## Continue` in `results/probes/p2.md` has the commands.
- Deviations: GPU 3 busy with another call's process, not used; in-engine oracle has no classifier; prompt prefilled whole in the engine (chunk path checked on vLLM captures); throughput mix is not set A. No `Stop if:` condition fired.
- Calls: 2026-12-19 p2: built and checked the scoring path; files (all under experiments/E-0168): code/{patch168,fitref168,pe168,st168,st168b,mkc168,test168,kat168,prep168,run168,score168,serve168,queue168,tab168,env168,env168e,job168,chain168,pivchain168,sum163,unexpl163,ref163}.*, results/{probes/p2.md,tab168.md,pe_table168.md,kat168.json,orc168_*.json,pe168_*.json,sum*b_*.txt,unexpl*168.txt,Q_G7_*.pt.piv,smoke,tp,items}, jobs.jsonl lines; on gs15 /SSD/actquant_rloop/E-0168. No file outside E-0168 changed.

## p4: scoring of the five locked plans (launched 2026-12-19 21:00)
Five plans smoked on non-verdict items (all five run; Zebra smoke item capped in all), verdict manifests built from the locked ids, 40 shards queued on gs15 (7 GPUs), estimated end 23:30, about 23 of 64 GPU-h used by the projection. No accuracy read. Three p2-edited files differ from the lock hashes (launcher, patch, helper), plans/manifests/analysis match. Details and commands: `results/probes/p4.md`. Analysis is a later call.
