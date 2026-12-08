# Moving the PI to gs15 (12-09 03:2x, D-040 / D-041)

Written by the login-node PI at hand-over. One PI at a time: the login-node session has stopped all its calls and
helpers (03:2x) and will not run again until the user says so.

## State at hand-over (12-09 ~04:20 KST)
- gs15 rebooted 04:07 KST; /NAS remounted by the user; aqrl_main restarted (mounts /NAS, /SSD; 8 GPUs, all free).
- E-0050: all 8 shards ended Exit 0 before the reboot; results in /SSD/actquant_rloop/E-0050 -> finalize / score / audit.
- E-0051: CPU unit test container ended Exit 1 (read its log under /SSD/actquant_rloop/E-0051 first).
- Old per-run containers aqrl_E-0050_* / aqrl_E-0051_* are exited: remove them (docker rm) after their results are read.
- /NAS small-file ops are slow (~0.25 s each): logs, temp files, eval data and models on /SSD (process/memory.md).

## On arrival (inside aqrl_main on gs15, as root)
0. Enter with IS_SANDBOX set (D-044): `docker exec -e IS_SANDBOX=1 -it aqrl_main bash` (aqrl_main was created without
   it; when it is next recreated add `-e IS_SANDBOX=1` to docker run, together with -v /NAS:/NAS -v /SSD:/SSD
   --gpus all --ipc=host --shm-size=64g --restart unless-stopped and the offline env).
1. Tools missing in the image: `apt-get update && apt-get install -y git` (git is not in actquant:tf5-gs15);
   install Claude Code and codex (npm / native installer) and log in (the user, interactively). Keep credentials and
   the GitHub push key readable by root only (eco_user is a shared account).
2. Code and records: /NAS/SJ/actquant/rloop and /NAS/SJ/actquant/search_tf5 were made by E-0052's test as tar copies,
   NOT git clones, and the search_tf5 copy was cut off (its tar pipe was killed 12-09 03:3x; it had been blocking
   aqrl_main for 40 min). Remove both copies and clone instead:
   `git clone -b rloop-records git@github.com:dlwns147/actquant /NAS/SJ/actquant/rloop` and
   `git clone -b search-tf5 git@github.com:dlwns147/actquant /NAS/SJ/actquant/search_tf5` (each branch holds its
   folder's contents at the repository root). Never touch the other folders in /NAS/SJ/actquant.
   Template clone: `git clone git@github.com:dlwns147/ai-research-loop-template /NAS/SJ/ai-research-loop-template`.
3. Open Claude in /NAS/SJ/actquant/rloop: .claude/settings.json prints the Resume. process/sites.md "## gs15" is this
   machine's block (sites.py name may print the container id: add it to the block's names if NEW SITE shows).
4. Recreate the hourly cron (PI check + `bash tools/push_records.sh`; on gs15 the script's paths must point at
   /NAS/SJ/actquant — first task below) and arm `python3 scripts/watch.py`.

## First tasks for the gs15 PI (in order)
1. E-0052 (open): the single-container tools are written but NOT installed: experiments/E-0052/code/gs15/* (+
   site_status.gs15.sh). Finish the fix round: install them as tools/gs15/*, make run.sh work from inside aqrl_main
   (setsid nohup, CUDA_VISIBLE_DEVICES, logs / .rc / .pid under /NAS/SJ/actquant/rloop/experiments/<E>/results/logs),
   adapt tools/push_records.sh / push_code.sh to /NAS paths, write site_notes "## gs15", re-run acceptance. Until
   then do NOT use tools/gs15/run.sh (it still creates one container per run, which the user rejected).
2. E-0050 (all 8 shards ended Exit 0; results in /SSD/actquant_rloop/E-0050): copy results into
   experiments/E-0050/results, finalize, score, audit (Codex); then remove the 8 exited containers.
3. E-0049 (not final, audit_2 fail): exec_4 was stopped before it ran anything: re-issue its brief
   (experiments/E-0049/calls/exec_4.PROMPT.md: byte-matched GGA arm on the saved 200 traces).
4. E-0051 (smoke_pending): 3-bit HQQ packing + kernels written; CPU rotated-cache test ran in container
   aqrl_E-0051_E-0051-unit3-cpu (check its log, then remove the container); then GPU unit test, smoke, full run.
5. E-0044 (smoke_pending, tf5 port done): its queue helper was stopped; start smoke5 on a free GPU, gate, full run.
6. E-0045: only the L40S FA2 reference is missing (gs14, kernel-test use); then close (audit).
7. E-0038: remaining steps re-measured on gs15 (both arms) — needs a prereg revision note first.
8. D-042 / D-043: after E-0050 / E-0051 / E-0044 no longer use them, delete /SSD/actquant_rloop's experiment folders
   (E-00xx) and assets/; KEEP /SSD/actquant_rloop/models (models always on /SSD, never on /NAS; new downloads there).

Slurm work (old stack, E-0038 / E-0044 references) waits for the login node; nothing is queued there now.
