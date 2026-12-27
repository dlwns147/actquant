#!/bin/bash
# CPU work on Slurm: the CPU partitions first; a GPU node when they would keep it waiting over 10 minutes (user 12-20).
# Usage: cpu_job.sh <name> <log> '<command>' [sbatch options: -c 8 --mem 32G -t 60 -d afterok:123]      prints the job id
# This machine's block in process/sites.md says where (no `CPU fallback:` line: the CPU partitions only):
#   - CPU partitions: -p <cpu partitions> -q <no-GPU QOS>
#   - CPU fallback: -p <GPU partitions with idle cards, the weakest first> -q <QOS> --gres=gpu:1
# The wait is Slurm's own forecast at submission; with a dependency (-d) that of a job without it. CPU_WAIT_S: the limit in seconds.
# Never left pending (user 12-20): still pending after CPU_WATCH_S (default 900; 0 = off) for a reason other than a dependency -> cancelled and
# sent to the GPU fallback, and when that pends too, run here on the login node (nice 19, 4 cores, the shared memory limit of login_cap.sh; never
# without it on a node that caps the user); the log says so.
set -u; [ $# -ge 3 ] || { sed -n '2,10p' "$0" >&2; exit 2; }
H=$(cd "$(dirname "$0")" && pwd); n=$1 log=$2 cmd=$3; shift 3; X=("$@"); O=(-c 4 --mem 16G -t 30 "$@")
if [ "${CPU_STAGE:-}" = local ]; then echo "cpu_job: $n ran on $(hostname -s) under nice 19 / 4 cores (Slurm kept it pending)" >> "$log"
  bash "$H/login_cap.sh" $$ > /dev/null 2>&1; r=$?; [ $r = 0 ] || [ $r = 3 ] || { echo "cpu_job: $n NOT run: its memory could not be limited here; submit it again" >> "$log"; exit 1; }
  k=$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:4])))')   # 4 of the cores this process may use
  cd "${CPU_DIR:-.}" || exit 1; nice -n 19 taskset -c "$k" bash -c "$cmd" >> "$log" 2>&1; rc=$?
  [ $rc = 137 ] && echo "cpu_job: $n was killed (137), probably over this node's shared memory limit (login_cap.sh): it needs a Slurm node" >> "$log"
  exit $rc; fi
read -ra C <<< "${CPU_PART:-$(python3 "$H/sites.py" get 'CPU partitions' 2>/dev/null | tr -d '`')}"
read -ra G <<< "${CPU_FALL:-$(python3 "$H/sites.py" get 'CPU fallback' 2>/dev/null | tr -d '`')}"
[ ${#C[@]} -gt 0 ] || { echo "cpu_job: no '- CPU partitions:' line for this machine in process/sites.md" >&2; exit 2; }
now=(); skip=0; for a in "${O[@]}"; do [ $skip = 1 ] && { skip=0; continue; }; case $a in -d|--dependency) skip=1;; -d*|--dependency=*) ;; *) now+=("$a");; esac; done
# soonest <options with -p a,b,c>: sets W (seconds until a start) and L (the options, soonest partition first). One forecast per partition: that of a
# list follows its first name (12-20: 765 min for a draining partition in front of two free ones).
soonest() { local a=("$@") i=0 k p at t=() ; for k in "${!a[@]}"; do [ "${a[$k]}" = -p ] && i=$((k + 1)); done
  for p in ${a[$i]//,/ }; do a[$i]=$p; at=$(sbatch --test-only "${a[@]}" "${now[@]}" --wrap true 2>&1 | sed -n 's/.*to start at \([0-9T:-]*\).*/\1/p' | tail -1)
    [ -n "$at" ] && t+=("$(( $(date -d "$at" +%s) - $(date +%s) )) $p"); done
  [ ${#t[@]} -gt 0 ] || { W=99999999 L=("$@"); return; }
  mapfile -t t < <(printf '%s\n' "${t[@]}" | sort -n); W=${t[0]%% *}; a[$i]=$(printf '%s\n' "${t[@]}" | cut -d' ' -f2 | paste -sd,); L=("${a[@]}"); }
gpu=0
if [ "${CPU_STAGE:-}" = gpu ]; then soonest "${G[@]}"; P=("${L[@]}"); gpu=1
else soonest "${C[@]}"; w=$W P=("${L[@]}")
  if [ "$w" -gt "${CPU_WAIT_S:-600}" ] && [ ${#G[@]} -gt 0 ]; then soonest "${G[@]}"
    [ "$W" -lt "$w" ] && { P=("${L[@]}"); gpu=1; echo "cpu_job: the CPU partitions would wait $((w / 60)) min: a GPU node instead" >&2; }; fi; fi
python3 "$H/slurm/disk.py" on; on=$?; [ $on -le 1 ] || exit 1
if [ $on = 0 ]; then K=1      # the command works in a copy of the project; what it changed is here when the job has left the queue (scripts/slurm/kjob --work)
  j=$("$H/slurm/kjob" --work --parsable "${P[@]}" "${O[@]}" -J "$n" -o "$log" -- "$cmd") || exit 1
else K=0; j=$(sbatch --parsable "${P[@]}" "${O[@]}" -J "$n" -o "$log" --wrap "$cmd") || exit 1; fi; echo "$j"
WS=${CPU_WATCH_S:-900}; [ "$WS" -gt 0 ] || exit 0
next=local; [ $gpu = 0 ] && [ ${#G[@]} -gt 0 ] && next=gpu
setsid nohup bash -c 'sleep "$1"; s=$(squeue -h -j "$2" -o "%T %r" 2>/dev/null); case $s in PENDING*Dependency*|"") exit 0;; PENDING*) ;; *) exit 0;; esac
  scancel "$2"; [ '"$K"' = 0 ] || python3 "$(dirname "$5")/slurm/disk.py" wait "$2"; echo "cpu_job: job $2 still pending after $1 s ($s): cancelled, next: $3" >> "$4"; shift 2; st=$1; shift 2
  CPU_STAGE=$st CPU_DIR=$PWD exec bash "$@"' _ "$WS" "$j" "$next" "$log" "$0" "$n" "$log" "$cmd" "${X[@]}" > /dev/null 2>&1 < /dev/null &
