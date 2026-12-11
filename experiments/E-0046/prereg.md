# E-0046 — Engineering: gs15 GPU lanes for this project (D-023)

- Id: E-0046
- Type: engineering. No research claim.
- Gap: Slurm queues were blocked by maintenance and are congested; gs15 (8x RTX PRO 6000 Blackwell 96 GB, shared) is
  allowed (D-023) but has no tooling for this project, no shared filesystem with the cluster, and a full docker disk.
- Code change: new
- Deliverables (project tools under /login2-data/leesangjun/SJ/actquant/rloop/tools/gs15/, used by every experiment):
  - `free_gpus.sh` — prints gs15 GPU ids with no process and < 1 GB used (one ssh call);
  - `push.sh <E>` — rsync experiments/<E>/code + inputs it lists, and the code tree it needs (search/ or search_tf5/,
    excluding save/ and data) to gs15:/SSD/actquant_rloop/; `pull.sh <E>` — results back into experiments/<E>/results/;
  - `run.sh <E> <run_id> <gpu_ids> <stack> "<cmd>"` — starts a detached container aqrl_<E>_<run_id> from an image
    already on gs15 (actquant:tf4-gs15 or actquant:tf5-gs15), mounts /SSD/actquant_rloop and /SSD/huggingface
    (read-only), with `<stack>` in {tf4, tf5} selecting the image, writes START / EXIT
    stamps to the run log, appends nothing on the login node (the PI / watch reconcile from the pulled log), prints
    `where: ssh:gs15:gpu<ids>` and the container name;
  - `status.sh <E> <run_id>` and `clean.sh <E>` (removes the experiment's /SSD copy and its exited containers;
    only aqrl_* containers and /SSD/actquant_rloop paths, never anything else);
  - `process/site_status.sh` gains gs15 lines: `end <run_id> EXIT <rc>` for our gs15 runs whose log has an EXIT stamp
    and no end line yet (watch.py wakes on them), plus a /SSD usage warning over 97%.
  - Images on gs15 (D-025, replaces the venv plan; the venv attempt was deleted): `actquant:tf5-gs15` built on gs15
    from E-0045's code/Dockerfile (FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel, transformers 5.26.0) and
    `actquant:tf4-gs15` FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel (already on gs15) + transformers 4.51.3 + the
    rest of search/requirements (recipe: build_pro_image.sh / build_pro_fix.sh, read with grep -v HF_TOKEN); KIVI CUDA
    extensions built for sm_120 in both. run.sh's `<stack>` picks the image.
  - Models: Qwen3-8B and Llama-3.1-8B-Instruct, reused from /SSD/huggingface when present, else copied once to
    /SSD/actquant_rloop/models/ (bulk copy without ControlMaster); the AWQ / HQQ assets E-0044 / E-0045 need.
- Revision 1 (12-08 10:21, before any result): docker images on gs15 instead of venvs (D-025).
- Acceptance: on one free gs15 GPU, (1) `free_gpus.sh` agrees with nvidia-smi; (2) tf4 env: the E-0044 one-item smoke
  pipeline runs end to end and its r0 replay reproduces the generated token; (3) tf5 env: E-0045's check_gpu.py passes
  (bf16 matmul, SDPA, KIVI kernel unit test); (4) push / pull / clean round-trip leaves no file of ours behind
  except the kept envs and models; (5) site_status.sh reports a finished test run as `end ...`.
- Budget: <= 4 GPU-h on gs15; executor <= $15.
- Where: gs15, only GPUs free at launch (D-023). Never touch other users' containers, files or GPUs.
- Actions: accepted -> site_notes gets the tool usage; E-0044's full run and E-0045's RTXPro6000 rows may use gs15
  (E-0044: all arms of an event run in one job, so GPU type does not enter its contrasts).
