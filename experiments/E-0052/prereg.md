# E-0052 — Engineering: one persistent gs15 container (D-039)

- Id: E-0052
- Type: engineering, small. tools/gs15 currently starts one container per run (aqrl_<E>_<run_id>); the user wants
  one container.
- Code change: small (tools/gs15/*: run.sh, status.sh, clean.sh, common.sh, process/site_status.sh gs15 part).
- Design: a persistent container `aqrl_main` (image actquant:tf5-gs15; mounts as today: /SSD/actquant_rloop rw,
  /SSD/huggingface ro; `--gpus all`; restart policy unless-stopped; created by run.sh if absent). run.sh <E> <run_id>
  <gpu_ids> tf5 "<cmd>" -> `docker exec -d aqrl_main bash -c 'CUDA_VISIBLE_DEVICES=<ids> ...'` with the same START /
  EXIT stamps, log and .rc file as now, records the in-container pid; status.sh reads the .rc / pid; clean.sh <E>
  removes the experiment's files and kills only that experiment's processes in aqrl_main (never the container while
  another experiment runs in it, never other containers). Interface of run.sh unchanged for callers.
- Acceptance: (1) two concurrent test runs on two free GPUs in aqrl_main each see only their GPU and write their own
  log / .rc; (2) site_status.sh reports both ends; (3) clean.sh E-0052 removes only E-0052's files and processes;
  (4) runs already in old per-run containers (E-0050 s0-s7, E-0051) keep working with status / pull / clean.
- Budget: <= 0.5 GPU-h; executor Sonnet <= $5.
