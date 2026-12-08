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

- Revision 1 (12-09, PI decision on exec_1's proposal, after D-041 / D-042): aqrl_main mounts gs15's /NAS and /SSD
  (no extra caps); run.sh keeps its interface and starts `docker exec -d -e CUDA_VISIBLE_DEVICES=<ids> -e
  AQRL_EXP=<E> -e AQRL_RUN=<rid> aqrl_main bash <script>` as root with cwd /NAS/SJ/actquant/<tree>, or, when called
  from INSIDE aqrl_main, `setsid nohup` with the same env; log, .rc and .pid in
  /NAS/SJ/actquant/rloop/experiments/<E>/results/logs/; no push (code / records via git branches search-tf5 /
  rloop-records); nothing new under /SSD/actquant_rloop; status / clean via the AQRL_EXP / AQRL_RUN environ lookup;
  clean kills processes only, never deletes /NAS records; legacy branch kept for E-0050 / E-0051 containers.
  Also deliver: process/site_status.gs15.sh (local nvidia-smi + .rc / .pid of open runs, for a PI inside aqrl_main),
  the "## gs15" section of process/site_notes.md (how executors run there), and a one-page MOVE.md (what the user /
  the gs15 PI does on arrival: clone rloop-records -> /NAS/SJ/actquant/rloop, search-tf5 -> /NAS/SJ/actquant/search_tf5,
  template clone, Qwen3.5-4B copy to /NAS/SJ/actquant/models, install / login Claude Code + codex in aqrl_main, push key).
  Acceptance (1)-(4) re-run from the login node AND from inside aqrl_main.
