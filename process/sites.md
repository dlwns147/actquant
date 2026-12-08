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
