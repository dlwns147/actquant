#!/bin/bash
# run.sh <E> <run_id> <gpu_ids> tf5 "<cmd>" — start <cmd> detached on gs15 as a process in the one container aqrl_main
# (E-0052 rev 1, D-039 / D-041). Works from the cluster login node (ssh + docker exec -d) and from inside aqrl_main
# (setsid nohup); same interface as before.
#   gpu_ids  host GPU ids, comma-separated (take them from free_gpus.sh); refused when a GPU has a compute process or
#            >= 1 GB used (GS15_ALLOW_BUSY=1 skips that check: acceptance tests of tiny workloads only). The run sees
#            only them (CUDA_VISIBLE_DEVICES=<gpu_ids>, as cuda:0..n-1).
#   tf5      the only stack (aqrl_main = actquant:tf5-gs15: torch 2.11 cu128, transformers 5.26.0). tf4 is refused:
#            old-stack code is ported to search_tf5 (D-040); no per-run containers (D-039).
#   cmd      bash, run as root from /NAS/SJ/actquant/search_tf5 (env TREE=<folder under /NAS/SJ/actquant> overrides,
#            e.g. TREE=rloop) in a subshell (an `exit N` in it still leaves the EXIT stamp and the .rc). gs15's own /NAS
#            and /SSD are mounted; /SSD/huggingface is shared (never write it). Records sync with the cluster only via git.
# Files, all in gs15:/NAS/SJ/actquant/rloop/experiments/<E>/results/logs/: <run_id>.sh (the run script), <run_id>.log
# ("START <epoch> gs15 GPUS=<ids> ..." ... "EXIT <rc> <epoch>"), <run_id>.pid (pid inside aqrl_main), <run_id>.rc
# ("<rc> <start> <end>", read by site_status.sh / site_status.gs15.sh). Every process of the run carries
# AQRL_EXP=<E> AQRL_RUN=<run_id> in its environment (status.sh / clean.sh find it by that).
# Launched from inside aqrl_main, the run also appends its end line to experiments/<E>/jobs.jsonl there (rule 6);
# launched from the cluster, it does not (the cluster's jobs.jsonl is not visible): site_status.sh reports the end.
# Prints the launch line for jobs.jsonl (with "pid"); append it yourself before / after as the brief says.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
[ $# -eq 5 ] || { sed -n '2,23p' "$0"; exit 2; }
E=$1; RID=$2; GPUS=$3; STACK=$4; CMD=$5; check_exp "$E"
[[ "$RID" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad run_id" >&2; exit 2; }
[[ "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || { echo "bad gpu_ids '$GPUS'" >&2; exit 2; }
[ "$STACK" = tf5 ] || { echo "stack must be tf5 (one container aqrl_main, D-039/D-040: port tf4 code to search_tf5)" >&2; exit 2; }
T=${TREE:-search_tf5}; [[ "$T" =~ ^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$ ]] || { echo "bad TREE '$T'" >&2; exit 2; }
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
L=$(logdir "$E"); CWD=$GS15_NAS/$T
ENDJ=""; [ "$GS15_IN_MAIN" = 1 ] && ENDJ=$GS15_PROJ/experiments/$E/jobs.jsonl
RUNSH=$(cat <<EOF
#!/bin/bash
# run $RID of $E (written by tools/gs15/run.sh $(date -Is)); started with AQRL_EXP=$E AQRL_RUN=$RID CUDA_VISIBLE_DEVICES=$GPUS
L=$L; R=$RID
echo \$\$ > \$L/\$R.pid
exec > \$L/\$R.log 2>&1 < /dev/null
s=\$(date +%s); echo "START \$s gs15 GPUS=\$CUDA_VISIBLE_DEVICES container=$GS15_MAIN stack=tf5 cwd=$CWD"
cd $CWD || { e=\$(date +%s); echo "EXIT 98 \$e (no $CWD)"; echo "98 \$s \$e" > \$L/\$R.rc; exit 98; }
(
$CMD
)
rc=\$?; e=\$(date +%s); echo "EXIT \$rc \$e"
echo "\$rc \$s \$e" > \$L/\$R.rc
J=$ENDJ
[ -n "\$J" ] && [ -f "\$J" ] && echo "{\"run_id\": \"\$R\", \"status\": \"\$([ \$rc = 0 ] && echo done || echo failed)\", \"rc\": \$rc, \"start\": \$s, \"end\": \$e, \"host\": \"gs15\"}" >> "\$J"
exit \$rc
EOF
)
B64=$(printf '%s\n' "$RUNSH" | base64 -w0)
# 1) checks and the run script (as root inside aqrl_main)
out=$(onmain <<EOF
set -u
[ -d $CWD ] || { echo "no $CWD in $GS15_MAIN (clone the branch first, MOVE.md)"; exit 3; }
if [ -s $L/$RID.pid ] && [ ! -f $L/$RID.rc ]; then
  p=\$(cat $L/$RID.pid)
  tr '\\0' '\\n' < /proc/\$p/environ 2>/dev/null | grep -qx AQRL_RUN=$RID && { echo "run $RID still runs (pid \$p)"; exit 3; }
fi
if [ "${GS15_ALLOW_BUSY:-0}" != 1 ]; then
busy=\$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
for g in \$(echo $GPUS | tr , ' '); do
  read -r u m < <(nvidia-smi -i \$g --query-gpu=uuid,memory.used --format=csv,noheader,nounits | tr -d ,)
  if echo "\$busy" | grep -qx "\$u" || [ "\$m" -ge 1024 ]; then echo "gpu \$g is in use (\$m MiB); pick from free_gpus.sh"; exit 4; fi
done
fi
mkdir -p $L && rm -f $L/$RID.rc $L/$RID.pid && echo $B64 | base64 -d > $L/$RID.sh || { echo "cannot write $L/$RID.sh"; exit 5; }
echo ok
EOF
); rc=$?
[ $rc = 0 ] || { echo "$out"; echo "launch refused (rc $rc)" >&2; exit $rc; }
# 2) start it detached
ENVS="CUDA_VISIBLE_DEVICES=$GPUS AQRL_EXP=$E AQRL_RUN=$RID GS15_GPUS=$GPUS"
if [ "$GS15_IN_MAIN" = 1 ]; then
  ( cd / && env $ENVS setsid nohup bash $L/$RID.sh > /dev/null 2>&1 < /dev/null & ) || { echo "setsid failed" >&2; exit 5; }
else
  E1=""; for kv in $ENVS; do E1="$E1 -e $kv"; done
  gs15 docker exec -d -w / $E1 $GS15_MAIN bash $L/$RID.sh || { echo "docker exec failed" >&2; exit 5; }
fi
# 3) wait for its pid (or an early .rc)
out=$(onmain <<EOF
for i in \$(seq 40); do [ -s $L/$RID.pid ] && break; sleep 0.25; done
[ -s $L/$RID.pid ] && echo "started pid \$(cat $L/$RID.pid)" || { echo "no pid after 10 s"; exit 6; }
EOF
); rc=$?
echo "$out"
[ $rc = 0 ] || { echo "launch failed (rc $rc)" >&2; exit $rc; }
PID=$(echo "$out" | sed -n 's/^started pid \([0-9]*\)$/\1/p')
# where / host: from the cluster "ssh:gs15:gpu<ids>" on host gs15; inside aqrl_main a local pid ("gs15:aqrl_main:gpu<ids>"
# on host = the container's hostname -s), so a watch.py running there checks it as its own process.
if [ "$GS15_IN_MAIN" = 1 ]; then WHERE=gs15:$GS15_MAIN:gpu$GPUS; HOSTN=$(hostname -s); else WHERE=ssh:gs15:gpu$GPUS; HOSTN=gs15; fi
echo "where: $WHERE"
echo "container: $GS15_MAIN"
printf '{"run_id": "%s", "exp": "%s", "event": "launch", "launched": "%s", "where": "%s", "host": "%s", "pid": %s, "container": "%s", "gpus": %d, "gpu_ids": "%s", "gpu_type": "%s", "stack": "tf5", "image": "%s", "log": "experiments/%s/results/logs/%s.log", "cmd": %s, "status": "running"}\n' \
  "$RID" "$E" "$(date -Is)" "$WHERE" "$HOSTN" "${PID:-null}" "$GS15_MAIN" "$N" "$GPUS" "$GS15_GPU_TYPE" "$GS15_IMAGE" "$E" "$RID" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$CMD")"
