status: failed        # abandoned 12-09: superseded by D-041 (gs15 container venue, no docker); see knowledge/outcomes.jsonl

# Report E-0052

**Summary (exec_1, 2026-12-09 ~03:00).** I implemented the registered design (a persistent `aqrl_main` with
/SSD/actquant_rloop rw, /SSD/huggingface ro, a private mount namespace per run, setpriv to eco_user, and
CUDA_VISIBLE_DEVICES per run). It is in `code/gs15/` plus `code/site_status.sh`. In round 1, acceptance (1), (3) and (4)
passed, after two bugs were found and fixed. Before the fixed code could pass every check, the registered design was
overtaken during this call:
- **D-041:** the PI recreated `aqrl_main` (created 17:50:07Z) with `/NAS:/NAS` and `/SSD:/SSD` rw, no `--init`, no
  CAP_SYS_ADMIN, apparmor default.
- **D-042:** "no new files under /SSD/actquant_rloop".

The registered design needs CAP_SYS_ADMIN and per-experiment folders under /SSD/actquant_rloop, so it cannot run as
written. Round 2 launches failed with rc 6 (unshare/mount refused in the PI's container). **Nothing was installed into
tools/gs15/ or process/**: the old per-run tools are unchanged, and E-0050 / E-0051 were not touched.

## Milestones
- [x] code written: `code/gs15/{common,run,status,clean}.sh` (new), the other tools copied unchanged; `code/site_status.sh`;
  `code/accept.sh` (acceptance driver); `code/probe.py` (what a run sees: GPU, uid, mounts; a 256x256 matmul).
- [x] sanity / acceptance round 1 (`results/logs/accept.log`, 02:43-02:48 KST, my own aqrl_main with the registered config)
- [ ] acceptance round 2 with the fixed code (`results/logs/accept2.log`): the launches failed because aqrl_main had been
  replaced (see above)
- [ ] install into tools/gs15 (not done: acceptance (1) did not pass on the container that now exists)
- n/a full run, score.py: this is an engineering experiment with no units or arms.

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`): `fac8f1a2038525dea8025f9d3da4e5a1915367fde55b16844ef451dd7b2013a8`.

## Calls
- 2026-12-09 exec_1 (Sonnet). Implemented the single-container tools in `experiments/E-0052/code/` and ran 2 acceptance
  rounds plus 1 debug run on gs15. Used GPUs 4 and 0 with GS15_ALLOW_BUSY=1 for a tiny matmul next to E-0050, as the
  brief allows. Found and fixed 2 bugs. Stopped as infeasible after D-041 / D-042. Changed files: only
  `experiments/E-0052/**` (code/, results/logs/, jobs.jsonl, report.md). Nothing outside it.

## Results (acceptance, round 1, the registered container config)
(1) **Two concurrent runs in aqrl_main.** Each saw only its own GPU and wrote its own log.
- E-0052-acc-a (gpu_ids 4) printed: `CUDA_VISIBLE_DEVICES 4`, `device_count 1`, and
  `dev 0 ... GPU-6ae98193-...`. That UUID is nvidia-smi index 4.
- E-0052-acc-b (gpu_ids 0) printed: `device_count 1` and `GPU-59893505-...`, which is index 0.
- Both ran as `uid 1001 gid 1001` with `cwd /NAS/SJ/actquant/rloop`.
- Each saw only its own experiment's mirror at /NAS/SJ (`['E-0052']`), and /login2-data/leesangjun/SJ was the same tree.
- `docker top aqrl_main` showed both runs' processes at the same time (accept.log lines 82-93).
- **Bug found:** the runs did not write EXIT or .rc. The test commands ended with `exit N`, which is inlined into the run
  script and ends it before the stamps. The old run.sh has the same behaviour. Fix: `<cmd>` now runs in a subshell
  `( ... )`, so `exit N` becomes the run's rc. This fix was not re-verified, because round 2 could not launch.

(2) **site_status.sh.** It printed `end E-0052-acc-old EXIT 0`, which comes from the .rc of a simulated old-style
container. The new lost-run check printed `end E-0052-dbg1 EXIT lost (no .rc and no live process in aqrl_main ...)`
for a run whose process had ended without an .rc. An `EXIT <rc>` line for an aqrl_main run that ends normally was
**not observed**, because of the bug above and round 2's failed launch.

(3) **clean.sh E-0052.**
- While the old-style `aqrl_E-0052_*` container ran, it refused (`still running ... nothing removed`, rc 3).
- **Bug found:** root inside the container has no CAP_SYS_PTRACE, so it cannot read the environ of the eco_user run
  processes. The first clean killed only the root launcher wrapper, and acc-c's eco_user `bash` and `sleep 900` survived.
- Fix: list and kill as eco_user (`docker exec -u 1001:1001`). After the fix, clean.sh killed exactly acc-c's 2
  processes (`sent SIGTERM 171 ... sent SIGTERM 179 ... left 0`).
- In round 2 it removed only `aqrl_E-0052_E-0052-acc2-old` and /SSD/actquant_rloop/E-0052.
- Afterwards: all 8 E-0050 containers and E-0051's container were still up, and E-0050 and E-0051 under
  /SSD/actquant_rloop were untouched.

(4) **Old per-run containers.** These read-only checks worked: `status.sh E-0050 E-0050-full-s0` (container state and
log tail), `status.sh E-0051 E-0051-unit3-cpu`, and `status.sh E-0050` (8 containers plus the .rc list). A simulated
old-style container went through status (running → exited, rc 0), then pull, then clean (refused while running, removed
after it exited). pull.sh is unchanged.

## Why infeasible as registered; smallest change that would fix it
The prereg fixes aqrl_main's mounts (/SSD/actquant_rloop rw, /SSD/huggingface ro) and the push/pull layout under
/SSD/actquant_rloop/<E>/. The /NAS/SJ mirror per experiment needs a private mount namespace, which needs CAP_SYS_ADMIN.
D-041 and D-042 replace all of this:
- aqrl_main mounts gs15's own /NAS and /SSD.
- That /NAS is writable only as root and is synced with the cluster through git.
- No new files go under /SSD/actquant_rloop.
- Sessions now run inside aqrl_main (process/sites.md "## gs15").

**Proposed revision** (the code gets simpler, and it no longer needs mount namespaces or extra caps):
- run.sh keeps the same interface and starts
  `docker exec -d -e CUDA_VISIBLE_DEVICES=<ids> -e AQRL_EXP=<E> -e AQRL_RUN=<rid> aqrl_main bash <E>/results/logs/<rid>.sh`.
  When it is called from inside aqrl_main, it runs `setsid nohup` with the same env instead.
  - It runs as root, with cwd = /NAS/SJ/actquant/<tree> on gs15, and the cmd in a subshell.
  - The log, `<rid>.rc` and `<rid>.pid` go to /NAS/SJ/actquant/rloop/experiments/<E>/results/logs/.
  - There is no push: code and records come through git.
- status.sh and clean.sh reuse the AQRL_EXP / AQRL_RUN environ lookup from `code/gs15/common.sh` (MAINPS_PY). With root
  runs, root can read their environ. clean.sh kills processes only and never deletes /NAS records.
- site_status.sh reads `.rc` / `.pid` from the experiments folder, plus the lost-run check from `code/site_status.sh`.
- Keep the legacy branch for the remaining old per-run containers (E-0050 s0-s7, E-0051) until they end.

Acceptance (1)-(4) would be the same, run from wherever the PI now invokes the tools (cluster or inside aqrl_main). The
PI has to decide that, and it changes the paths, so I did not implement it here.

## Breakdown and outputs
Not applicable (engineering; no units, arms or score.py). Run outputs are quoted above. The full logs are
`results/logs/accept.log` (round 1), `results/logs/accept2.log` (round 2) and `results/logs/E-0052-acc*.log`.

## Deviations from the prereg
- I tested on GPUs 4 and 0 while E-0050 held them, using GS15_ALLOW_BUSY=1, a test-only override added to run.sh: a
  256x256 matmul, < 50 MB, allowed by the brief. The free-GPU check itself stays the default.
- The "old per-run container" for (3) and (4) was simulated (same name scheme and runs/.sh/.rc layout, no GPU). The old
  run.sh refuses busy GPUs, and the real E-0050 / E-0051 containers were only read, never cleaned.
- There is no per-run CPU cap in aqrl_main. The old containers had 4 CPUs per GPU, and the prereg does not ask for a cap.

## Problems / what a fix round needs
- A PI decision on the revised design above (D-041 / D-042). After that: a prereg revision, then re-run acceptance on
  the PI's aqrl_main.
- Observed on gs15 while I worked: an IDE server (cursor-server) and `tail -f /dev/null` processes run as root inside
  aqrl_main (the PI's or user's session). Any clean.sh must keep matching by AQRL_EXP only and never kill by user or
  command name.
- D-042 deletes /SSD/actquant_rloop later. E-0050 / E-0051 still live there, so the legacy branch of status/pull/clean
  is needed until they end.

## Cleanup
- Deleted on gs15:
  - /SSD/actquant_rloop/E-0052: 176 K in round 1, 56 K for dbg1, 144 K in round 2, each removed by clean.sh.
  - Containers aqrl_E-0052_E-0052-acc-old and aqrl_E-0052_E-0052-acc2-old (round 1's was gone before my wait loop; I
    did not see who removed it).
  - acc-c's surviving processes, killed by exact pid through clean.sh.
  - Check afterwards: 0 containers named *E-0052*, no E-0052 folder, 0 E-0052 processes in aqrl_main.
- The aqrl_main I created at 02:43 was removed and recreated by the PI at 17:50Z. I left the current aqrl_main alone
  (the PI's, D-041).
- Deleted locally: experiments/E-0052/results/tmp/ (before/after snapshots, already in the logs). I made no files under
  /login2-data/leesangjun or /data-store1/leesangjun.
- Kept: code/ (the implementation and acceptance driver for the next round) and results/logs/ (evidence).
