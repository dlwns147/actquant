#!/bin/bash
# free_gpus.sh [-v] — print gs15 GPU ids that have no compute process and < 1 GB used, comma-separated (from the cluster:
# one ssh call; inside aqrl_main: local nvidia-smi). -v also prints the rows it decided on (index, memory.used MiB,
# processes) to stderr. Inside a container nvidia-smi may not list other containers' processes: the < 1 GB rule still holds.
source "$(dirname "$0")/common.sh"
Q='nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits; echo ---; nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader'
if [ "$GS15_IN_MAIN" = 1 ]; then out=$(bash -c "$Q"); else out=$(gs15 "$Q"); fi || { echo "free_gpus: nvidia-smi failed" >&2; exit 1; }
echo "$out" | awk -F', *' -v v="${1:-}" '
  $0 == "---" { apps = 1; next }
  !apps { idx[NR] = $1; uuid[$1] = $2; mem[$1] = $3; order[++n] = $1; next }
  apps && NF >= 2 { busy[$1]++ }
  END {
    s = ""
    for (i = 1; i <= n; i++) { g = order[i]; p = busy[uuid[g]] + 0
      if (v == "-v") printf "gpu %s used %s MiB procs %d\n", g, mem[g], p > "/dev/stderr"
      if (p == 0 && mem[g] + 0 < 1024) s = s (s == "" ? "" : ",") g }
    print s }'
