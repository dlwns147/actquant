# Handover: gs15 container (163f1ef530de) -> Slurm cluster (gsai-login-2) — 2026-12-18 21:3x KST
User: "slurm 에서 진행하게 정리ㅓ해봐". Replaces process/handover_gs15_to_cluster.md (12-11).

## State
- No model call, run or helper is open on gs15. Records are on branch rloop-records (pushed); kit 2e688c2.
- Cluster checkout /login2-data/leesangjun/SJ/actquant/rloop: moved to rloop-records. Its uncommitted 12-17/18 state (E-0128 p72, p75-p79,
  E-0138 p3, E-0140; ~2,200 files) is kept in the LOCAL branch `cluster-local-261218` there (not pushed, not merged): read with `git show cluster-local-261218:<path>`.
- Its process/calls_running.txt of 12-18 listed 3 calls; none of those processes is alive.
- Codex / Claude session ids do not resume there: every next call is a fresh call from its packet.

## Files copied today to /data-store1/leesangjun/SSD/SJ/actquant_rloop (seen in jobs as /SSD/actquant_rloop)
- E-0128/p52 (calib152.pt = the Eq. 8 2K table), E-0128/code_gs15_1218 (gs15 code; its fq125.py is the one the archived plans ran on, same md5 as
  E-0128/code125/fq125.py; E-0128/code/fq125.py on the cluster is a DIFFERENT version), E-0138 (16K backward harness calib138.py), E-0152/{ids,plans}.
- WikiText: /data-store1/leesangjun/SSD/huggingface/{datasets/wikitext,hub/datasets--wikitext}. W4 model already there, config and index md5 equal (weights not hashed).
- Raw per-row generations of the 7 MB archive stay on gs15; their per-item accuracies are in experiments/E-0153/results/p3_lock.json (git).

## Next actions (in order; no GPU until 3)
1. rwe1 revision 1 (fresh `cx` or `cxm` author call; packet rev_1: task.md, facts/ + E-0153 p3, reviewed.md = derivation.md, review.md = review_1.md), then a fresh
   proof review by `cl`. Open points of review 1: (a) Eq. 8 uses the full-sequence gradient, C_w the token-local one: define both and list future-token paths as a
   C_w omission; (b) the live-error bound needs a live replay of the same plan: limit the claim to clamped C_w or state a transfer assumption; (c) sharper margin
   sqrt(C_A) - sqrt(C_B) > eps_A + eps_B; (d) cite cak1 steps 4, 5, 8; (e) drop or size the sparse probe; (f) the archive test needs an "unresolved" outcome.
   Useful: under clamping one all-heads replay per WIDTH fills the table, i.e. 5 replays for the menu {2,3,4,6,8}.
2. Reading of E-0153 p3 (`next`, CPU): do pair differences on common (item, seed, job) cells agree with a single score per plan, and what ceiling follows? Uses p3_lock.json only.
3. Replay pilot on Slurm (<= 6 GPU-h) only after forecasts are frozen: two 7 MB plans, generic 16K streams, clamped vs live, same-plan null, both gradients,
   full square vs per-head squares.
- Pilot comparisons with gs15 rows: RTXPro6000 only (H200 does not reproduce gs15).

## Slurm
- tools/slurm/vllm_job.sbatch runs the gs15 venv and paths unchanged. Its log goes to /data-store1 slurm_logs; the admin notice of 12-16 asks for /local-data
  (sites.md "Job scratch"): an executor ports this before any large batch.
- Pool seen 21:2x KST: RTXPro6000 n98-n101 up, 12 jobs running, none of ours.

- Checked 21:27 KST, job 1834344 (RTXPro6000 n98, rc 0): Eq. 8 table, WikiText, p3_lock.json open; W4 model loads and runs a 2K forward in HF (12.8 GiB).
  Script: experiments/E-0128/code/move/smoke_slurm_1218.sh. Two traps it found (jobs 1834338, 1834342, 1834343 failed on them):
  the vLLM venv has no `datasets` / `pandas` -> HF work uses /usr/bin/python3 with PYTHONPATH cleared; WikiText is a `datasets` CACHE on a read-only mount ->
  copy it to a writable HF_DATASETS_CACHE first, then load_dataset("wikitext", "wikitext-2-raw-v1"). HF falls back to a slow reference kernel for the recurrent layer
  (no flash-linear-attention), as a 16K pilot timing must expect. NOT checked: a 16K backward and the vLLM codec path on Slurm today.
- Job 1834338 is logged `done` in jobs.jsonl but its Python step failed (the command had no `set -e`).

## Opening the PI there
- Open ONE session in /login2-data/leesangjun/SJ/actquant/rloop (not search/: the cron wake of 12-18 21:15 ran in search/, could not read rloop/ for lack of
  permission, and did nothing). Use the permission mode used before. Then: `git pull`, `bash hooks/session-start.sh .`, continue Now.
- gs15: the local automatic wake is off (kit.json `"wake": false`, a local uncommitted line; set it back when a PI returns to gs15).

## Correction (12-18 22:1x, PI on Slurm)
- WRONG above: "code_gs15_1218 fq125.py is the one the archived plans ran on". That file (md5 63882a57) refuses 3-bit state, and 18 of the 31 locked plans (17 of the 22 in the 7 MB pairs) use 3 bit. p52acc.sh puts code52 first
  on PYTHONPATH (289394ed); later stages used code69 (298f62ca) and code74 (3ad49f3a). All accept 3 bit. The archived accuracies stand.
- The real versions are now in /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0128/codec_versions_gs15/. Default decode and prompt-end encoding are the same in all of them (diffs: late switch, debug flags, p74 replay).
- code74 `replay_chunk` runs the network in chunks (p74: stride 16) and applies the deployed fused kernel per token inside each chunk, carrying the PureWrite queue: the deployed write schedule WITHOUT a stride-1 network run
  (E-0128 p74: about 25 s per whole plan on 32 x 2K windows; differs from stride 1 only as a 1-ulp perturbation does).
