# Sites
<!-- One block per machine or container the project runs on (PROCESS.md, "Moving to another site"). Only machine
facts here; research state stays in the other files. -->

## gsai-login-2
- Session opened at: /home1/leesangjun/SJ/actquant/search (search/.kit-root -> the project root)
- Project root: /home1/leesangjun/SJ/actquant/rloop (Python: .venv/bin/python); code + data: /home1/leesangjun/SJ/actquant/search, search_tf5
- Claude binary: auto
- Compute: Slurm (jobs aqrl_*, partition pools in site notes; no sacct; 64 GPU-h per experiment, 1500 total);
  gs15 via ssh (8x RTX PRO 6000 Blackwell, shared: only GPUs free at launch; default ssh server); gs14 (8x L40S,
  shared) for kernel tests only; never other servers
- Assets: /home/leesangjun/SSD/SJ/actquant_rloop/<E> (files > 50 MB); images /home/leesangjun/images (tf5:
  actquant_tf5_261208.tar); gs15 /SSD/actquant_rloop
- Template clone: /home1/leesangjun/SJ/ai-research-loop-template (pull with GIT_SSH_COMMAND="ssh -i ~/.ssh/sj_key_2 -o IdentitiesOnly=yes")
- Site notes: process/site_notes.md "## gsai-login-2"
- Probe: process/site_status.sh

## gs15
- Session opened at: /SSD/actquant_rloop/work/rloop (clone of branch rloop-records)
- Project root: /SSD/actquant_rloop/work/rloop; code: /SSD/actquant_rloop/work/search_tf5 (branch search-tf5);
  the old search/ = branch main of actquant at /SSD/actquant_rloop/work/actquant (only if an old-stack run is needed)
- Claude binary: auto (install Claude Code + codex for the user eco_user, or inside aqrl_main)
- Compute: local GPUs 0-7, shared with other users and the NLP project: only GPUs free at launch
  (nvidia-smi); every run is a process in the one container aqrl_main (actquant:tf5-gs15), CUDA_VISIBLE_DEVICES per
  run; no Slurm from here (Slurm work waits for the login node); gs14 for L40S kernel tests via ssh only if keys exist
- Assets: /SSD/actquant_rloop/models (Qwen3-8B, Qwen3.5-4B, Llama-3.1-8B), /SSD/huggingface (shared, read only)
- Template clone: /SSD/actquant_rloop/work/ai-research-loop-template (git clone; pull hourly)
- Site notes: process/site_notes.md "## gs15"
- Probe: process/site_status.gs15.sh (local nvidia-smi + .rc files; to be written on arrival)
- Moving note: the account eco_user is SHARED; keep Claude / Codex credentials and the GitHub push key readable by
  this user only; one PI at a time (the login-node session stops when the gs15 session starts).
