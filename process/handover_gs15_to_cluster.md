# Handover: gs15 container (163f1ef530de) -> cluster (gsai-login-2) — written 2026-12-11 10:50 UTC (D-062)

## State at hand-over
- Records: branch rloop-records, pushed (github.com:dlwns147/actquant). Cluster checkout /login2-data/leesangjun/SJ/actquant/rloop
  (= /NAS/SJ/actquant/rloop seen from gs15) is STALE (on main, partly deleted): on arrival fetch and check out
  rloop-records (or clone fresh next to it); do not trust its files.
- Code repo search_tf5: /SSD/actquant_rloop/work/search_tf5 on gs15 (branch search-tf5, clean except untracked .claude/, data_local/);
  cluster copy /login2-data/leesangjun/SJ/actquant/search_tf5 is stale. Experiment code lives in rloop under experiments/E/code
  (travels with git) but its env.sh files hard-code gs15 paths (/SSD/actquant_rloop/work/..., /SSD/huggingface): a Slurm run needs
  a ported env.sh first (executor call), not a path edit by the PI.
- Raw rows, models, calibration traces: gs15 local SSD /SSD/actquant_rloop/{E-0096,E-0097,E-0098}/ and /SSD/huggingface; not on the NAS.
- No Codex / Claude call is running. Codex / Claude session ids do not resume on the cluster.

## Runs that keep going on gs15 (container 163f1ef530de; detached; job.sh writes end lines into the rloop checkout ON gs15)
| run_id | GPU | progress at 10:50 UTC | when it ends |
|---|---|---|---|
| E-0097-Tc-4_knap_long | 1 | e90 144/200, then new200 (chain) | E-0097 scoring when all 4 arms x 400 exist |
| E-0097-Tc-2_knap_short_kl | 4 | e90 121/200, then new200 | same |
| E-0097-Tc-3-e90 (adopted pid 762189) | 2 | e90 113/200 | same |
| E-0097-Tc-3-new200 | 0 | new200 0/200 | same |
| E-0097-Tc-6_progressive | 3 | e90 116/200, then new200 | same |
| E-0098-freeze | 5 | A1-A5 calib dNLL; KVTuner search 84/150 | then S stages 3a-3d (report.md "## exec_3" Needs GPU; --merge results/freeze,results/freeze_a6) |
| E-0098-s1-part2 | 7 | S1 vs A1/A2/A4/A6 picks (batch 16; 32 OOMed) | rerun after E-0098-freeze for A3/A5 |
| E-0098-a6-then-ssmoke | 6 | DONE 10:49 (results/freeze_a6) | merge into freeze (stage 4) |
| E-0097-Tc-2-e90 (adopted pid 759510) + E-0097-Tc-2-new200 | 4 + 6 | arm 2 split 11:00 | same as other E-0097 arms |
- To check from the cluster: `ssh gs15` then `docker exec -e IS_SANDBOX=1 163f1ef530de bash -lc 'cd /SSD/actquant_rloop/work/rloop && python3 scripts/watch.py --lanes'`
  (or run the PI there for the duration). Their end lines and results land in the gs15 checkout: commit + push them from gs15
  (`git add -A experiments/E-0097 experiments/E-0098 && git commit && git push`), then pull on the cluster.
- Rows to score live on gs15 /SSD: scoring (finalize, score.py) runs on gs15, or the raw files are copied to cluster storage first.

## Open on arrival (G-31 programme; details in RESEARCH.md Now)
1. Check Slurm availability (sites.md gsai-login-2; was in maintenance 12-09, D-040) and which GPUs (SealKV CUDA encoders need sm_90: an H100 partition could run the repo encoders; on gs15 exec_4's exact torch path is used).
2. E-0098: S stages after freeze + A6; then freeze C (stage 4), then 400-item generation rows (cap 100 GPU-h).
3. E-0097: score when all arms x 400 end; audit.
4. Next gated candidate: pressure-aware KV-only scheduler, state fp32, vs ElasticKV / StateTier (Q-046 open line).
- PI stopped 2026-12-11 12:10 UTC (D-063): no watcher armed, no call running.
- Arriving (PROCESS.md "Moving"): on gsai-login-2 pull the template clone and this repo (rloop-records), run `bash hooks/session-start.sh .`, then continue RESEARCH.md Now. watch.py there will show the gs15 runs as `away`: bring each end line over (commit + push from gs15, pull) and `--ok` it.
