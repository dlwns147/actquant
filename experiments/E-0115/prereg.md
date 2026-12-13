# E-0115 — calibration + precision pilot for the evict+quantize vs PK question (disjoint train items; no verdict units)
Status: design repair with data (PROCESS), <= 2 GPU-h. Serves C-0165 / E-0114 (dropped at review 4 for an unverified SE).
Units: the 60 MATH train L4-5 items of E-0113 calib113.json (disjoint from E-0111 pools), 4 samples each (seed 64000+idx+k, k=0..3), cap 16,384.
Arms (all fp32 state, all at PK's accounted peak via bytes113.solve): PK (E-0111 vllm111 PK arm, same settings as E-0111), SnapKV-D b in {2,3,4,8} (E-0113 vllm113.py audit mode).
Outputs:
1. Calibration (BreadthKV rule, fixed now): b_cal = argmax accuracy over {2,3,4,8} on the 240 runs; ties -> fewer bits. Written to results/calib.json BEFORE any later prereg.
2. Precision: for each b vs PK, the item-level paired differences (per sample and averaged over 4 samples), discordance rate per sample, the cross-sample correlation of item differences, and the implied SE of a 3-seed mean on n = 1086 items (variance components: between-item and within-item across samples). results/pilot_se.json. The 1086 verdict items are never run.
3. Cap rates and mean output length per arm.
No verdict is drawn from this pilot.
