# Sites
<!-- One block per machine or container the project runs on (PROCESS.md, "Moving to another site"). Only machine
facts here; research state stays in the other files. -->

## gsai-login-2
- First GPUs: gs14 :: 0-7 :: ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14
- First GPUs: gs15 :: 0-7 :: ssh gs15 :: paused user 12-21: not used for now
- gs14 runs: ALL cards 0-7 (user 12-28 21:18: "GS14 GPU 다 써 그냥"; replaces 4-7 only of 19:42), Slurm to the full beside it; cards 4-7 are shared with another user's container balatro (user 12-27 18:03: "4~7번 같이 써 그냥"; it held 5 to 8 GB a card; the 36 GB limit on ours was LIFTED by the user 12-27 20:4x: "4~7 메모리 제한도 풀어봐"; never touch balatro; name the card, --on gs14:4: a card with its job never counts as free); worker pattern experiments/E-0187/code/gs14w187.sh, containers aqrl_e185..e188; never touch other users' containers, no model copies to /SSD.
- Download: never on this login node (14 GB user cap); fetch on gs15 inside aqrl_main to /SSD/huggingface and rsync / tar-over-ssh to /data-store1/leesangjun/SSD/huggingface, or a CPU Slurm job writing to /data-store1 (GPU jobs that need it: --dependency=afterok)
- Session opened at: /login2-data/leesangjun/SJ/actquant/rloop from 2026-12-18 (before: search/ with .kit-root; a wake there could not read rloop/)
- Project root: /login2-data/leesangjun/SJ/actquant/rloop (Python: .venv/bin/python); code + data: /login2-data/leesangjun/SJ/actquant/search, search_tf5
- Claude binary: auto
- Compute (D-064): the First GPUs, then shared = Slurm as much as needed (jobs aqrl_*, pools in site notes; no sacct; 64 GPU-h per experiment, no total); never other servers
- Shared queue: Slurm: NO own cap on the number of aqrl_ jobs in any pool (user 12-24 10:38: "제한안해도 된다고"; replaces 4 / 8 / 12 per pool), filled with gated work: 80 GB+ `-p A100-80GB,H200 -q add_hpgpu`; `-p H200-ZT,H200-PCIe-ZT,B200-ZT -q zt`;
  `-p RTXPro6000 -q normal` (tf5 image via experiments/E-0098/code/slurm98.sbatch: bitwise equal to gs15); 48 GB pool only
  when nothing bigger fits. E-0098 exec_5: H200 does NOT reproduce gs15 (token splits at small margins, dNLL order flips):
  any run compared with gs15 rows goes to RTXPro6000 only
  vLLM 0.35 runs on Slurm (12-14, user "이미지를 새로만들면되잖아"): tools/slurm/vllm_job.sbatch = image actquant:tf5-gs15 + the gs15 venv copied to
  /data-store1/.../actquant_rloop/venvs/vllm (mounted at the gs15 path; `import vllm` verified in that image on gs15), plus work/e108_code and
  models/q35_4b_w4awqclipstd_bf16; gs15 env*v.sh run unchanged. Smoke jobs 1773112 (RTXPro6000, queue est. start 12-15 17:21), 1773141 (H200), 1773142 (B200-ZT) pending.
- Job scratch: /local-data/user-data/leesangjun/job_<job id> on each compute node (cluster admin notice 12-16): Slurm jobs write logs, outputs and caches there (`#SBATCH --output=/local-data/user-data/%u/job_%j/slurm/%x_%j.out`, example /shared-data/example/sbatch_example.sh) and copy only the log and needed results back at exit (trap EXIT). gs15 runs are unaffected.
- Admin warning 12-21 20:1x (jobs 1863330, 1863355 wrote Slurm logs to /login2-data): EVERY sbatch uses -o /local-data/user-data/%u/job_%j/slurm/%x_%j.out and copies the log to the login disk once in its EXIT trap (pattern: E-0185 code/sjob185.sh + slurm185.sbatch); no streaming writes to /login2-data from jobs.
- n84 too (r3954, 12-30 19:24, the same error). n88, n91 (RTX6000ADA) 12-30 17:07, 17:14: two jobs of ours (r3922, r3924, vLLM) got a GPU that CUDA could not open ('No CUDA GPUs are available', device_count 1); n85 of the same kind works, cause not known. Exclude n84, n88, n91 until a job runs clean there. 12-31 19:0x: the same on SOME cards of n78, n79, n80 (RTXA6000) and n89 (RTX6000ADA): other jobs of ours on the same nodes ran clean at the same time, so it is the card, not the node; send the failed job again.
- n95 (L40S) 12-23 00:18: job 1873209 died of a CUDA uncorrectable ECC error (one GPU, index not known). Exclude n95 for our jobs (--exclude=n95, E-0189 code/sjobcmd189x.sh) until a job of ours runs clean there. 12-24 13:55: still ONE bad GPU there (r429 died in its first minute, four others ran): usable for short jobs that may be resent. 14:09: with the good GPUs busy every new job lands on the bad one: exclude n95 unless its other seven GPUs are free.
- A100 (any node) 12-24: no fp8e4nv in Triton there: every run of the generation engine (br185 / br190 / lin191 / res194 / pen194), exact-state arms and token replays too, dies after 3 to 6 min. Use H200, RTXPro6000, L40S. The gradient / law replays of steps 9-12 (run194t, run194k) did run on A100.
- B200-ZT (n126) 12-26: the generation engine (br185 family) dies at the first decode step ('CUDA error: no kernel image is available', 3 of 3 jobs of track kv). H200-PCIe-ZT (`-q zt`) starts it.
- n119 (A100-80GB) 12-24: two jobs of ours (r57 07:12, r80 07:28) died of a CUDA "invalid access of peer GPU memory over nvlink or a hardware error". Exclude n119 until a job of ours runs clean there.
- Assets: /data-store1/leesangjun/SSD/SJ/actquant_rloop/<E> (files > 50 MB); images /data-store1/leesangjun/images (tf5:
- /data-store1 has a 2,000 GB user quota (`quota -s`); it filled on 2026-12-23 05:44 and a job died in torch.save. Check it before writing records; large temporary files go to node-local /tmp. Again 12-23 19:56 (6 jobs lost): finished records are parked in /login2-home/leesangjun/actquant_rloop_parked/ (same relative path; home quota 100 GB). 12-27: home is full (88 GB); parked to /login2-data/leesangjun/SJ/actquant_rloop_parked/ too (500 GB quota, 143 GB left; few large files only, its file count is over quota); links left in place.
  actquant_tf5_261208.tar); gs15 /SSD/actquant_rloop
- Template clone: /login2-data/leesangjun/SJ/ai-research-loop-template (pull with GIT_SSH_COMMAND="ssh -i ~/.ssh/sj_key_2 -o IdentitiesOnly=yes")
- CPU jobs: `bash scripts/cpu_job.sh <name> <log> '<command>' [-c 8 --mem 16G -t 30]` (tests, builds, analyses: never here; the log on a shared path)
- CPU partitions: -p cpu-max10 -q nogpu
- CPU fallback: -p RTX2080Ti,TITANRTX -q normal --gres=gpu:1
- Site notes: process/site_notes.md "## gsai-login-2"
- Probe: process/site_status.sh
- Ssh gs15: ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15
- Run scratch: ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 docker exec -i aqrl_main :: /SSD/actquant_rloop/E-*

## gs15
- Download: inside aqrl_main (`docker exec aqrl_main ...`) to /SSD/huggingface (D-051); HF_TOKEN from the container env, never printed
- Session opened at: /NAS/SJ/actquant/rloop (clone of branch rloop-records), inside aqrl_main (the CIFS /NAS is
  writable only as root, i.e. from the container; the host user eco_user cannot write it)
- STALE below (user 12-18): the PI worked on gs15 in /SSD/actquant/rloop (= /SSD/actquant_rloop/work/rloop), see the gs15-nas block; checked 12-18 21:5x from Slurm: its HEAD 8ac302b7 is in origin, only kit.json (`wake` false) differs; search_tf5 there is pushed.
- Project root: /NAS/SJ/actquant/rloop; code: /NAS/SJ/actquant/search_tf5 (branch search-tf5). NOTE: gs15's /NAS
  (//141.223.181.75/storage, 99% full, 1.6 TB free) is NOT the cluster's /login2-data/leesangjun/SJ: the two sync only
  through git (rloop-records, search-tf5); /NAS/SJ/actquant already holds other, older folders — never overwrite them.
- Claude binary: auto (install Claude Code + codex inside aqrl_main)
- Compute: local GPUs 0-7, shared with other users and the NLP project: only GPUs free at launch; every run is a
  process in aqrl_main (actquant:tf5-gs15; /NAS:/NAS, /SSD:/SSD), CUDA_VISIBLE_DEVICES per run; no Slurm from here
- Assets: models ONLY in /SSD/huggingface/<org>/<name> (Qwen/Qwen3.5-4B original, actquant/q35_4b_w4awqclipstd_bf16 = our W4; moved 12-15, user); /SSD/actquant_rloop/models holds only symlinks for old scripts — new briefs use the /SSD/huggingface paths;
  large raw outputs on /SSD too; /NAS holds only code and records;
  /SSD/huggingface shared, never written by us
- Template clone: /NAS/SJ/ai-research-loop-template (git clone; pull hourly)
- Site notes: process/site_notes.md "## gs15"
- Probe: process/site_status.gs15.sh (local nvidia-smi + .rc files; to be written on arrival)
- Containers we create always get `-e IS_SANDBOX=1` (D-044; bypassPermissions as root); aqrl_main has it (recreated 12-09
  from image actquant:tf5-gs15-main, the committed old container).
- Moving note: eco_user is a SHARED account: keep Claude / Codex credentials and the GitHub push key readable by
  us only; one PI at a time (the login-node session stops when the gs15 session starts).

## gs15-nas (5db169831d83, 163f1ef530de)
- Left again: 2026-12-18 21:3x KST (user: back to Slurm); handover process/handover_gs15_to_slurm_1218.md; local wake off (kit.json wake false, uncommitted here).
- Arrived again: 2026-12-18 02:20 KST (D-133: Slurm / login node down; PI here). Local uncommitted gs15 state of 12-11..12-17 kept in `git stash` ('gs15 local state before 12-17 sync'); origin had the same files except a few gs15-only logs.
- GPUs 3 and 6 usable by the PI; the PI runs in container 163f1ef530de (D-136); jobs use any GPU shown free.
- Left: 2026-12-11 21:10 KST (D-062 / D-063: PI moves back to the cluster); jobs launched here keep running in container 163f1ef530de and write their end lines into this checkout (commit + push them from here; handover process/handover_gs15_to_cluster.md).
- Cron wake: container 163f1ef530de has no crontab; the kit's `wake.py loop` (pid 2111442, started by install_hook --machine; never end it) is the cron wake (watch.py: "cron wake ok (loop)"). A second start truncates loop.lock (issue 261217-2324): write the live pid back into ~/.cache/rloop/wake/loop.lock.
- Arrived: 2026-12-09 04:30 KST (user: "slurm 에서 진행되던 search 를 여기서 진행"); the login-node PI session is not used from now on (one PI at a time).
- Session opened at: /NAS/SJ/actquant/search (cwd only; a container on gs15 with the cluster NAS mounted at /NAS by cifs)
- Project root: /SSD/actquant_rloop/work/rloop (git clone of rloop-records on the LOCAL gs15 SSD; /NAS is unstable / slow, D-041 "최대한 빨리" 12-09 06:4x); code: /SSD/actquant_rloop/work/search_tf5 (branch search-tf5); the /NAS/SJ/actquant/{rloop,search_tf5} copies are stale / partly deleted: do not use
- Claude binary: auto (the Cursor extension's native binary); Codex: /root/.cursor-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex (logged in, ~/.codex)
- Container: created by the user (create line unknown); export IS_SANDBOX=1 for every Claude CLI call (root)
- Compute: local GPUs 0-7 (8x RTX PRO 6000 Blackwell 96 GB, shared gs15: only GPUs free at launch); runs are local
  processes (nohup, CUDA_VISIBLE_DEVICES, START / EXIT stamps); no docker CLI here; Slurm through ssh ai_cluster_23
  (gsai-login-2: remote -> lab_desktop -> 141.223.25.23, /root/.ssh/config, key gs15nas_ed25519); gs14 / gs15 host via gs02
- Stack: torch 2.11.0+cu128, transformers 5.26 (= tf5) installed in the container itself; git + ssh installed by apt 12-09
- Assets: models in /SSD/huggingface/<org>/<name> (D-051; new downloads go there, e.g. Qwen/Qwen3.5-2B); /SSD/actquant_rloop = per-experiment files; models/ = symlinks only (moved 12-15)
- Template clone: /NAS/SJ/ai-research-loop-template (git pull; github.com -> sj_key_2)
- GitHub push: sj_key_2 (root-only, /root/.ssh); NOTE /NAS here is NOT the login node's /home1 (different filesystems)
- Site notes: process/site_notes.md "## gs15-nas"
- Probe: process/site_status.gs15-nas.sh (free local GPUs -> idle lanes, /SSD > 97%; D-049)
- Machine settings (12-18 06:5x KST): kit 899d053 applied after the user asked why not (install_hook.py --machine: launch guard, effort cap, pushes off, user hook, ssh reuse, wake registration); wake.py list shows this root watched.
