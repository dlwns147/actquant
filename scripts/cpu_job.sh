#!/bin/bash
# CPU work on Slurm: the CPU partitions first; a GPU node when they would keep it waiting over 10 minutes (user 12-20).
# Usage: cpu_job.sh <name> <log> '<command>' [sbatch options: -c 8 --mem 32G -t 60 -d afterok:123]      prints the job id
# This machine's block in process/sites.md says where (no `CPU fallback:` line: the CPU partitions only):
#   - CPU partitions: -p <cpu partitions> -q <no-GPU QOS>
#   - CPU fallback: -p <GPU partitions with idle cards, the weakest first> -q <QOS> --gres=gpu:1
# The wait is Slurm's own forecast at submission; with a dependency (-d) that of a job without it. CPU_WAIT_S: the limit in seconds.
set -u; [ $# -ge 3 ] || { sed -n '2,7p' "$0" >&2; exit 2; }
H=$(cd "$(dirname "$0")" && pwd); n=$1 log=$2 cmd=$3; shift 3; O=(-c 4 --mem 16G -t 30 "$@")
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
soonest "${C[@]}"; w=$W P=("${L[@]}")
if [ "$w" -gt "${CPU_WAIT_S:-600}" ] && [ ${#G[@]} -gt 0 ]; then soonest "${G[@]}"
  [ "$W" -lt "$w" ] && { P=("${L[@]}"); echo "cpu_job: the CPU partitions would wait $((w / 60)) min: a GPU node instead" >&2; }; fi
sbatch --parsable "${P[@]}" "${O[@]}" -J "$n" -o "$log" --wrap "$cmd"
