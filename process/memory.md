# Project memory
<!-- The project's own memory (travels with git). One line per item, newest last, <= 3 KB; printed in every Resume.
User instructions go to process/directives.md (how to work) or CHARTER.md 2a (research directions), not here. -->

- (12-07) pointer: the user's paths like /home/leesangjun1/SJ/... mean /home1/leesangjun/SJ/...; the session opens at actquant/search (code repo), the project root is the sibling actquant/rloop.
- (12-08) lesson: hourly checks die with the session (watch.py runs in the session): on every resume recreate a session cron (hourly, minute 17) that runs the PI hourly check, and re-arm watch.py; 12-08 the session was down 12:46-22:20 and finished gs15 runs sat idle 9 h.
- (12-08) lesson: never run docker prune / system-wide cleanup on shared servers (gs15, gs14): only our image tags, aqrl_* containers and /SSD/actquant_rloop.
- (12-08) preference: the user wants short Korean progress notes every hour, and the template update applied when it changes.
- (12-09) pointer: records are pushed hourly to branch rloop-records of github.com/dlwns147/actquant by tools/push_records.sh (D-035); main and the user's working tree are never committed.
- (12-09) pointer: site gs15-nas = a container on gs15 with the cluster NAS at /NAS (cifs) and the tf5 stack installed; git was apt-installed there; export IS_SANDBOX=1 before `ex`; no push key yet.
