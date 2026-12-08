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
- Session opened at: /NAS/SJ/actquant/rloop (clone of branch rloop-records), inside aqrl_main (the CIFS /NAS is
  writable only as root, i.e. from the container; the host user eco_user cannot write it)
- Project root: /NAS/SJ/actquant/rloop; code: /NAS/SJ/actquant/search_tf5 (branch search-tf5). NOTE: gs15's /NAS
  (//141.223.181.75/storage, 99% full, 1.6 TB free) is NOT the cluster's /home1/leesangjun/SJ: the two sync only
  through git (rloop-records, search-tf5); /NAS/SJ/actquant already holds other, older folders — never overwrite them.
- Claude binary: auto (install Claude Code + codex inside aqrl_main)
- Compute: local GPUs 0-7, shared with other users and the NLP project: only GPUs free at launch; every run is a
  process in aqrl_main (actquant:tf5-gs15; /NAS:/NAS, /SSD:/SSD), CUDA_VISIBLE_DEVICES per run; no Slurm from here
- Assets: models and large downloads ONLY on /SSD (/SSD/actquant_rloop/models: Qwen3-8B, Qwen3.5-4B, Llama-3.1-8B; D-043);
  large raw outputs on /SSD too; /NAS holds only code and records;
  /SSD/huggingface shared, never written by us
- Template clone: /NAS/SJ/ai-research-loop-template (git clone; pull hourly)
- Site notes: process/site_notes.md "## gs15"
- Probe: process/site_status.gs15.sh (local nvidia-smi + .rc files; to be written on arrival)
- Containers we create always get `-e IS_SANDBOX=1` (D-044; bypassPermissions as root); aqrl_main has it (recreated 12-09
  from image actquant:tf5-gs15-main, the committed old container).
- Moving note: eco_user is a SHARED account: keep Claude / Codex credentials and the GitHub push key readable by
  us only; one PI at a time (the login-node session stops when the gs15 session starts).
