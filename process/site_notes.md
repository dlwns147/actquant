# Site notes for executors (actquant, append to every executor brief)

## gsai-login-2
- SPEED RULE (D-077, user 12-12): every run uses the fastest ACCEPTED path: packed KV / state / W4 storage with fused kernels, CUDA graphs, and the largest batch that fits (D-070); a path is accepted only after stored == codec oracle, B1 vs max-B and short vs full Tmax token-identical, and accuracy-equivalent to the reference. Report tok/s and peak per run; a slow path is a defect to fix (E-0098 exec_10 fast hybrid engine).

- Project root (records): /login2-data/leesangjun/SJ/actquant/rloop. Code and data: /login2-data/leesangjun/SJ/actquant/search
  (read its CLAUDE.md section you need; probes `tests/*.py`, judges `tests/analysis/*.py`). Write new scripts in
  `experiments/<E>/code/` (or new files under search/tests/rloop/); never edit an existing probe or shared helper in
  place — a change to a shared file of search/ is a prereg change: report `blocked`.
- GPUs: the order is in process/sites.md (`First GPUs:` lines); this old line (gs15 default, gs14 only kernel tests) was replaced by the user 12-21. Never gs11 or other servers.
- DEFAULT VENUE NOW (D-040, 12-09): Slurm is in maintenance; run everything on gs15 inside the one container
  aqrl_main (actquant:tf5-gs15; mounts /NAS:/NAS and /SSD:/SSD, D-041) with tools/gs15/run.sh (E-0052 makes run.sh use
  aqrl_main: docker exec, never docker run). Old-stack (4.x) code is
  ported to the tf5 stack in search_tf5 rather than run on Slurm.
- gs15 tools (E-0046): tools/gs15/free_gpus.sh; push.sh <E>; run.sh <E> <run_id> <gpu_ids> tf5 "<cmd>" (container
  aqrl_<E>_<run_id> from actquant:tf5-gs15, START / EXIT stamps, prints where); status.sh <E> <run_id>; pull.sh <E>;
  clean.sh <E>. Read tools/gs15/README or the script headers before first use. Slurm tf5 jobs: /login2-data/leesangjun/
  sbatch/actquant/tf5_job.sh (loads /data-store1/leesangjun/images/actquant_tf5_261208.tar).
- gs14 facts (12-08): `ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14`; 8x L40S 46 GB (sm_89), driver 560.35
  (CUDA 12.6: a cu128 build may not load; use cu126 wheels or check first); SHARED (other users, NLP): only GPUs
  with no process and < 1 GB used at launch (12-08 10:58 only GPU 4 was free). Docker root / is 99% full (16 GB
  free): never load an image there; use an image already on gs14 (e.g. pytorch/all_set:2.6.0-cuda12.6-cudnn9-devel)
  and put any env / build under /SSD/actquant_rloop (81 GB free, 96%); delete it when the test ends.
- gs15 facts (12-08): `ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15` (user eco_user, docker group); 8x RTX PRO 6000
  Blackwell 96 GB (sm_120), driver 580.178 (CUDA 13.0). SHARED with other users and the NLP project (containers
  sj_nlp, sj_llmeff, ...): before a launch pick only GPUs with no process and < 1 GB used (`nvidia-smi
  --query-gpu=index,memory.used --format=csv` + `--query-compute-apps`), set CUDA_VISIBLE_DEVICES to them, never
  touch other containers or processes. gs15 does NOT see /home1 or /NAS of the cluster: code and inputs are pushed
  (rsync over the same ssh) to /SSD/actquant_rloop/<E>/ and results pulled back. Docker (D-025, root freed by the
  user: ~104 GB free on 12-08): our images are actquant:tf5-gs15 (FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel,
  transformers 5.26) and actquant:tf4-gs15 (FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel, present there,
  transformers 4.51.3, the recipe of /login2-data/leesangjun/sbatch/actquant/build_pro_image.sh); containers aqrl_<E>_<run>.
  /SSD has ~219 GB free (94%): models in /SSD/huggingface (shared, read-only to us) are reused, our own copies go to
  /SSD/actquant_rloop/models/ and are deleted when no open experiment needs them.
  Bulk transfers use `-o ControlMaster=no -o ControlPath=none` (a shared connection starves the NLP pollers).
- Attention backend (12-08): quant/base.py loads models with flash_attention_2 and SILENTLY falls back to sdpa when
  flash-attn is missing (utils/func.py paths use sdpa). The Slurm image actquant:260518 has flash-attn; the RTXPro6000
  images (actquant:261031pro, tf4/tf5 on gs15) and the tf5 image do not (FA2 does not officially support sm_120).
  Every run records the backend it actually used (`model.config._attn_implementation`) in jobs.jsonl / report.md,
  and arms of one comparison use the same backend (pin it explicitly; never compare an FA2 run with an sdpa run).
  RTXPro6000 numbers are a different GPU type: never compared with L40S / A100 numbers inside one contrast.
- You are on the shared login node: only edit files, submit / inspect jobs and read small outputs there. Every
  computation (GPU or CPU) runs as a Slurm job you submit yourself. No `python -m rloop` (the engine is gone).
- Every job runs inside the actquant docker image through `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh "<cmd>"`
  (cwd inside = /NAS/SJ/actquant/search; /login2-data/leesangjun is mounted at its own path, /data-store1/leesangjun/SSD is /SSD;
  /login2-data/leesangjun/SJ is also /NAS/SJ). Start every command with
  `pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && `.
- Partitions (D-017): list several so a job starts on the first free one. 48 GB pool: `-p L40S,RTX6000ADA,A6000 -q normal`.
  80 GB+ pool: `-p A100-80GB,H200 -q add_hpgpu` (one QOS per job, so the two pools are separate submissions; use the
  shorter queue, `squeue -p <part> -t PD | wc -l`). Never RTXPro6000 (image untested there). When arms of one
  comparison run in DIFFERENT jobs, pin them to one GPU type (`-p <one type>`) and record gpu_type in jobs.jsonl;
  arms computed inside the same job may use any type.
- GPU probe example (shown with L40S; use the pool list above): 
  `sbatch -p L40S -q normal --gres=gpu:1 --cpus-per-task=4 --mem=64G -J aqrl_<run_id> -o /login2-data/leesangjun/SJ/actquant/rloop/experiments/<E>/results/logs/<run_id>.log --wrap "bash -c 'echo START \$(date +%s) \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh \"pip install ... && python3 -u /login2-data/leesangjun/SJ/actquant/rloop/experiments/<E>/code/x.py ...\"; rc=\$?; echo EXIT \$rc \$(date +%s); exit \$rc'"`
- Benchmarks (HELMET / LongBench / RULER generations): `-p A100-80GB -q add_hpgpu --exclude=n65,n84,n49,n80,n60`
  (H200 also allowed), same GPU type within any comparison; LONGBENCH_MAXLEN=16384 on every LongBench run. Never
  RTXPro6000 (the image has no kernels there). A benchmark on any other GPU type needs the user's approval.
- CPU job: `sbatch -p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G -J aqrl_<run_id> -o <log> --wrap "..."`
  (same START / EXIT stamps, same cpu_job.sh wrapper). Never heavy work on the login node.
- Every job name starts with `aqrl_`. 4 CPUs per GPU. No --time. Queues are congested: a pending job is not a failure.
  After sbatch, append the launch line to experiments/<E>/jobs.jsonl (`"where": "slurm:<id>"`) and check
  `squeue -h -j <id> -o %T,%r` once. sacct is not used on this cluster: run time comes from the START / EXIT stamps.
- Never run `sacct`, `scontrol write batch_script`, `pkill -f` / `pgrep -f`, or `find /`. Kill only exact PIDs; cancel
  only job ids you created; never touch other jobs (dkrm*, rmc*, p12*, p1110*, gent_*, t1*, de*, rec_*, safety*,
  blkchk*, qt_*). After `scancel` of a RUNNING docker job, queue the ghost cleanup on its node:
  `sbatch -J ghost_<node> -p <partition> -q <qos> -w <node> --gres=gpu:1 --cpus-per-task=1 --mem=4G -o /login2-data/leesangjun/out/actquant/cpu/ghost_<node>_%j.out --wrap "bash /login2-data/leesangjun/SJ/tools/rm_ghost_containers.sh"`.
- Never read or print HF_TOKEN (read sbatch scripts only through `grep -v HF_TOKEN`); never read ~/.ssh, ~/.claude,
  ~/.codex/auth.json. Never edit a .sh / .py used by a running job in place (write .new, then mv). Jobs delete their
  own temporary files. No git commits.
- Smoke-test every new probe on ONE item (one Slurm job) before the full run (12-02: an OOM and a missing no_grad
  cost two runs); torch.no_grad / inference_mode in every forward.
- Cleanup (D-022, D-023): before you end, delete every temporary file you created: in the project, under
  /login2-data/leesangjun and /data-store1/leesangjun (Slurm side), and on gs15 under /SSD/actquant_rloop (plus exited
  aqrl_* containers you made) (scratch scripts, install logs, caches, one-off venvs, /tmp files of your jobs); write scratch work in
  experiments/<E>/results/tmp/ and remove it. Never create files in /login2-data/leesangjun itself. Keep only what the report
  cites; a venv a later call still needs is listed in report.md with its path and the condition to delete it.
- Disk: raw arrays and result files above ~50 MB go to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/<E>/` (in the
  container `/SSD/SJ/actquant_rloop/<E>/`) with a pointer file in results/.
- Assets: Qwen3-8B 16K; the J archive `search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats` (10,520
  configs with J); verdict outputs per arm under `search/save/awq_table/*/m_helmet200_a100`, `m_lb16k_a100`; logit
  passes under `search/save/logit/`; configs in `archs.csv` of each arm directory. Memory budgets 4.548 … 6.368 GiB
  (CHARTER §4), memory <= b is a hard bound for every arm (search/compute_mem.py).

## gs15-nas (163f1ef530de, 5db169831d83)

- You run INSIDE a container on gs15. PROJECT ROOT IS /SSD/actquant_rloop/work/rloop and tf5 code is
  /SSD/actquant_rloop/work/search_tf5 (local SSD, since 12-09 06:4x). The /NAS/SJ/actquant/{rloop,search_tf5} folders
  are stale / partly deleted: never read or write them; any path /NAS/SJ/actquant/rloop or /NAS/SJ/actquant/search_tf5
  in existing scripts means the /SSD/actquant_rloop/work/ one (fix such paths in your experiment's own files).
  /NAS (cifs) is unstable: no caches, tmp or checkpoints there. /NAS/SJ/actquant/search (old stack) and
  /NAS/SJ/actquant/wheels503 are still read-only inputs. The container's own python already is the tf5
  stack (torch 2.11 cu128, transformers 5.26): run directly, no docker (there is no docker CLI here), no Slurm.
- GPUs: 8x RTX PRO 6000 Blackwell 96 GB, SHARED with other users: before a launch use only GPUs with no process and
  < 1 GB used (`nvidia-smi --query-gpu=index,memory.used --format=csv`), set CUDA_VISIBLE_DEVICES. Launch with
  `nohup bash -c 'echo START $(date +%s) $(hostname) GPUS=$CUDA_VISIBLE_DEVICES; <cmd>; rc=$?; echo EXIT $rc $(date +%s)' > <log> 2>&1 &`
  and record `"host": "$(hostname -s)"` (now 163f1ef530de), `"where": "local:gpu<ids>"`, `"pid"` in jobs.jsonl. sdpa attention (no FA2 on sm_120).
- Models: /SSD/huggingface/<org>/<name> (D-051: new downloads go there; Qwen/Qwen3.5-2B, Qwen/Qwen3-8B); legacy copies still at /SSD/actquant_rloop/models (Qwen3.5-4B, Llama-3.1-8B-Instruct) until they move.
- /SSD is 95% full (176 GB free) and /NAS 99%: delete what you create when it is not cited.
- 12-28 08:4x GPU types for the generation engine (fp8e4nv in Triton needs compute capability 8.9 or higher): L40S, RTX6000ADA (48 GB, same generation; added 12-28, first run of ours there not yet seen), RTXPro6000, H200 run; RTXA6000, RTX3090, RTXA5000, A100 (Ampere) do not; B200-ZT does not; RTX4090 has 24 GB (runs of 100 slots take 26 to 29 GB).
