#!/bin/bash
# 12-04: S2 splits only the problems it finds (one per scan), so the breadth directive alone gave one thread per scan.
# At the next restart window (>= 3 h after the 09:15 restart), open four PI threads that each ask for an
# independent search-METHOD / search-METRIC gap class (the threads find and verify the gap themselves), then restart.
cd /login2-data/leesangjun/SJ/actquant/rloop
until [ $(date +%s) -ge $(date -d '2026-12-04 12:20' +%s) ]; do sleep 120; done
P=$(python3 -c "import json;print(json.load(open('process/engine.json'))['pid'])")
# wait up to 40 min for a moment without child model calls; then stop anyway (calls are resumed)
for i in $(seq 120); do [ -z "$(ps --ppid $P -o pid=)" ] && break; sleep 20; done
kill $P; while kill -0 $P 2>/dev/null; do sleep 2; done
python3 -m rloop thread new "Search-METHOD gap (efficiency): 162/200 stage-2 batches improved no budget and target picks came late (rounds 149-174). Find, in the literature and in the archive traces, why the current multi-budget search wastes evaluations in the joint W/KV/pruning space, and derive a search method with a stated theoretical property (e.g. convergence or regret under the hard memory constraint) that reaches the same or better metric per evaluation. Not a knapsack derivative; test against the archive search at equal evaluations."
python3 -m rloop thread new "Search-METRIC gap (decision level): every fidelity-to-FP16 reading on prose ranks the knapsack below s0le although the knapsack wins, and errors are decision errors in answer identity (R17, ICL 38 vs 5). Find whether a benchmark-free metric derived from a theory of how quantization error changes discrete decisions (not J, not a graveyard item) ranks intact configurations as the verdict does; calibration only on non-verdict data."
python3 -m rloop thread new "Pruning-axis coupling gap: ThinK channel pruning and K/V quantization both perturb attention logits; find (literature + measurement) a theory of how they compound per layer and whether a search metric or search move that respects this coupling changes which configurations win at equal memory (no loss additivity or decomposition analysis, charter §3). The axis is in the charter but no thread studies it."
python3 -m rloop thread new "Length-transfer gap: the procedure must hold for every length (1K-1M); Llama's lead grows 16K->64K, Qwen3 loses recall at 32K and every 128K pick overspent. Find whether a search metric measured at a short length predicts the configuration ranking at longer lengths, and derive from theory what must be measured so one procedure transfers across lengths."
nohup python3 -u -m rloop cycle --max-iters 100000 > process/run_cycle_$(date +%m%d%H%M).log 2>&1 &
echo "- $(date '+%Y-%m-%d %H:%M'): S2 split only one thread per scan despite the breadth directive; engine stopped, four PI gap threads opened (search-method efficiency, decision-level metric, pruning coupling, length transfer), engine restarted." >> process/CHANGELOG.md
sleep 90; tail -12 $(ls -t process/run_cycle_*.log | head -1)
