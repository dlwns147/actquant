# Project memory
<!-- The project's own memory (travels with git). One line per item, newest last, <= 3 KB; printed in every Resume.
User instructions go to process/directives.md (how to work) or CHARTER.md 2a (research directions), not here. -->

- (12-07) pointer: the user's paths like /home/leesangjun1/SJ/... mean /home1/leesangjun/SJ/...; the session opens at actquant/search (code repo), the project root is the sibling actquant/rloop.
- (12-08) lesson: hourly checks die with the session (watch.py runs in the session): on every resume recreate a session cron (hourly, minute 17) that runs the PI hourly check, and re-arm watch.py; 12-08 the session was down 12:46-22:20 and finished gs15 runs sat idle 9 h.
- (12-08) lesson: never run docker prune / system-wide cleanup on shared servers (gs15, gs14): only our image tags, aqrl_* containers and /SSD/actquant_rloop.
- (12-08) preference: the user wants short Korean progress notes every hour, and the template update applied when it changes.
- (12-09) pointer: records are pushed hourly to branch rloop-records of github.com/dlwns147/actquant by tools/push_records.sh (D-035); main and the user's working tree are never committed.
- (12-09) pointer: the PI moved to gs15 inside aqrl_main at /NAS/SJ/actquant/rloop (MOVE.md); the login-node checkout is a stale copy until the records branch is pulled back.
- (12-09) lesson: gs15 /NAS is CIFS (99% full) and is not remounted automatically after a reboot; check `mount | grep cifs` before starting aqrl_main, else /NAS inside the container is the empty local folder.
- (12-09) lesson: gs15 /NAS (CIFS) writes big files fast (256 MB in 2.9 s) but each small-file create / delete costs ~0.25 s (200 files: 49 s): never untar / rsync trees of many small files there; clone once, keep logs, temp files and eval data on /SSD, move bundles as one tar file.
- (12-09) preference: every docker container we create gets -e IS_SANDBOX=1 so Claude Code can use bypassPermissions inside it (D-044).
- (12-09) lesson: before touching gs15 containers or /NAS folders, check for a live PI there (process/calls_running.txt on /NAS, claude / codex processes, recent mtimes): 04:5x the login-node session recreated aqrl_main (killing the gs15 PI's 4 executors) and partly rm -rf'd /NAS/SJ/actquant/{rloop,search_tf5} while that PI was working there. Only one PI acts; a hand-over means the old session stops touching shared state.
- (12-09) pointer: site gs15-nas = a container on gs15 with the cluster NAS at /NAS (cifs) and the tf5 stack installed; git was apt-installed there; export IS_SANDBOX=1 before `ex`; ssh keys + config in /root/.ssh (github, gs02, ai_cluster_23 via lab_desktop). /NAS here != login node /home1.
- (12-09) lesson: a fresh clone in a container has no git identity: set repo-local user.name dlwns147 / user.email as in earlier record commits before the hourly commit.
- (12-09) preference: replies to the user in Korean (D-050).
- (12-09) preference: models are downloaded to /SSD/huggingface/<org>/<name> (D-051), not to project folders.
- (12-09) lesson: never pkill -f with a pattern that also appears in the current shell's command line (it kills that shell and its background calls); kill by exact pid.
- (12-09) lesson: an executor brief must stop at 'ready' (never 'launch'); the Codex pre-launch check comes before any full run (E-0055 launched unchecked; checked after the fact).
- (12-09) lesson: start a scout batch from PROCESS.md step 1's command block, not by copying an older batch's run.sh (prGv's run.sh lacked the packet steps: Gw3u's first run failed with no packets, rerun as run2.sh).
- (12-09) lesson: `ex` only starts the call; write $D/calls/exec_N.PROMPT.md first (PROCESS.md step 5 brief block) — E-0059 exec_1 started without it and ended at once.
- (12-09) preference: never hold work for the user's answer (D-052): decide open questions with the best-supported default, record why, proceed.
- (12-09) lesson: in this container PID 1 is 'sleep infinity', which never reaps orphans: an ended detached process stays a zombie and 'kill -0 <pid>' keeps succeeding. Never chain jobs with 'while kill -0 PID'; wait on an end line / log stamp or 'ps -o stat= -p PID | grep -qv Z'. E-0055 s0le waited 1.5 h on a zombie.
- (12-09) lesson: when editing a copied brief, check the old '## This call' block is fully gone before `ex` (exec_4 of E-0061 first started with two This-call blocks; stopped and restarted).
- (12-09) lesson: never co-locate a long-context job with a batch-200 GSM8K job on one GPU without a memory cap: E-0061 lost mkniah-r2 and lookup-ppl-r2 to co-tenant OOM (78-88 GiB GSM8K peaks); briefs state co-tenant peaks.
- (12-09) lesson: scout_batch.sh areas are split on ';' or ',' and matched as terms; one long phrase matches 0 papers (first FwXU start stopped at once).
- (12-09 15:20) lesson: before moving a job onto a GPU that looks idle, check the other experiments' chains for a pending next step on that GPU (E-0067 chain-g2 was between steps; its HE+ step then took 46 GB).
- (12-09 15:32) lesson: a scout batch for the Transformer track must get a scoped observations.md (hybrid lines removed, scope line on top): dense-wkv-mQfg with the full hybrid-heavy observations returned 3 hybrid candidates.
- (12-09 16:40) lesson (site gs15 container): PID 1 is 'sleep' and never reaps, so a finished detached job stays a zombie and any 'while kill -0 <pid>' wait loop hangs forever (E-0068 nothink lane stuck 2 h on GPU 0). Briefs must forbid pid-based job chaining here: chain inside one job (sequential commands) or wait on the jobs.jsonl end line.
- (12-09 18:12) lesson: literature.py slice matches area terms as substrings of map rows; multi-word areas ('benchmark sensitivity') hit nothing — use single stems (rotation, outlier, flips, proxy, evaluation).
- (12-09 19:40) lesson: arm the watcher only with the Bash tool's run_in_background (never '&' / disown in a foreground command: the wake then never reaches the PI).
- (2026-12-10 02:45) lesson: never search from / (D-011; it walks /NAS): the PI's own find ran 36 min, and the E-0082 executor did the same. Search only the project root; site paths are in process/sites.md.
- (12-10 09:10) lesson: do not hold idle lanes for focus purity or for a long review loop on a minor check (E-0088: 4 review rounds, then cancelled; 3-6 GPUs idle ~2 h). Start the arms that cannot change (references, uniform) at once while the rest of the prereg is reviewed.
- (12-10 10:45) lesson: watch.py --lanes reported GPU 5 idle while 4 processes (E-0093 exec_2 tests + E-0091 smoke) had just started on it; before giving a GPU to a probe, check nvidia-smi --query-compute-apps, not only the lane checker. Executors also took a GPU their brief reserved for another experiment.
- (12-10 11:25) cleanup: deleted /SSD/huggingface/actquant_E-0068 and actquant_E-0076 qweights (W3 / W4-GPTQ, closed experiments, ~28 GB; rebuildable from their code) at /SSD 98%.
- (12-10 20:58 KST) lesson: the container clock is UTC; times told to the user must be KST (UTC+9) and say so — I quoted UTC times ("12:45") as if local.
- (12-10 21:30 KST) fact: dense engines engine85 / engine93 / engine93x quantize K AND V in a Hadamard-rotated head_dim basis (search_tf5/model/kv_rotation.py, enable_kv_rotation(parts='kv'); packed stores rotated K/V, Q rotated per step). So dense 'KIVI' in E-0085 / E-0089 / E-0091 / E-0094 = KIVI + Hadamard (QuaRot-style). Hybrid (e61 / hybrid90 / E-0090) has NO rotation. Say so in every dense-vs-hybrid comparison and paper table.
