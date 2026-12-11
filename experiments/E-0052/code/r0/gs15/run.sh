#!/bin/bash
# run.sh <E> <run_id> <gpu_ids> <stack> "<cmd>" — start <cmd> detached on gs15: stack tf5 runs as a process in the one
# persistent container aqrl_main (E-0052, D-039; created here when absent), stack tf4 in its own container aqrl_<E>_<run_id>.
#   gpu_ids  host GPU ids, comma-separated (take them from free_gpus.sh); the launch refuses a GPU that has a process or
#            >= 1 GB used (GS15_ALLOW_BUSY=1 skips that check: acceptance tests of tiny workloads only). The run sees only
#            them, as cuda:0..n-1 (aqrl_main: CUDA_VISIBLE_DEVICES=<gpu_ids>; tf4: the container's --gpus).
#   stack    tf4 = image actquant:tf4-gs15 (torch 2.7.1 cu128 + transformers 4.51.3, cwd /NAS/SJ/actquant/search) or
#            tf5 = image actquant:tf5-gs15 (torch 2.11 cu128 + transformers 5.26.0, cwd /NAS/SJ/actquant/search_tf5);
#            env TREE=<tree> overrides the cwd. Both images are built on gs15 by build_images.sh.
#   cmd      bash, run from that cwd in a subshell (an `exit N` in it still leaves the EXIT stamp and the .rc). Cluster paths work: /NAS/SJ and /login2-data/leesangjun/SJ are the experiment's pushed
#            mirror (push.sh), /SSD/huggingface is gs15's model store (read-only), /SSD/actquant_rloop/models our copies.
# User eco_user (1001) for the workload (every file stays removable without root), HF offline. tf4 containers: 4 CPUs per
# GPU; aqrl_main has no per-run CPU cap. aqrl_main runs: in-container pid in runs/<run_id>.pid, env AQRL_EXP / AQRL_RUN.
# The run log is experiments/<E>/results/logs/<run_id>.log (pull.sh brings it back); it starts with
# "START <epoch> gs15 GPUS=<ids>" and ends with "EXIT <rc> <epoch>"; the exit code also goes to runs/<run_id>.rc on gs15,
# which process/site_status.sh reads. Nothing is written on the cluster: append the printed launch line to jobs.jsonl.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
[ $# -eq 5 ] || { sed -n '2,16p' "$0"; exit 2; }
E=$1; RID=$2; GPUS=$3; STACK=$4; CMD=$5; check_exp "$E"
[[ "$RID" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad run_id" >&2; exit 2; }
[[ "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || { echo "bad gpu_ids '$GPUS'" >&2; exit 2; }
case "$STACK" in tf4) T=${TREE:-search}; IMG=$GS15_IMAGE_tf4;; tf5) T=${TREE:-search_tf5}; IMG=$GS15_IMAGE_tf5;; *) echo "stack must be tf4 or tf5" >&2; exit 2;; esac
D=$GS15_ROOT/$E; N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
if [ "$STACK" = tf5 ]; then NAME=$GS15_MAIN; else NAME=aqrl_${E}_${RID}; fi
OLD=aqrl_${E}_${RID}   # per-run container name (tf4 runs; tf5 runs before E-0052): never reused for a new run
LOGC=/NAS/SJ/actquant/rloop/experiments/$E/results/logs/$RID.log
LOGH=$D/nas/actquant/rloop/experiments/$E/results/logs/$RID.log
RUNSH=$(cat <<EOF
#!/bin/bash
cd /NAS/SJ/actquant/$T || exit 98
s=\$(date +%s); echo "START \$s gs15 GPUS=$GPUS container=$NAME stack=$STACK"
(
$CMD
)
rc=\$?; e=\$(date +%s); echo "EXIT \$rc \$e"
echo "\$rc \$s \$e" > $D/runs/$RID.rc
exit \$rc
EOF
)
# aqrl_main only: root part of the run (private mount namespace made by unshare -m in the docker exec), then eco_user.
# A failure before the workload starts writes "97 <start> <end>" to the .rc (so site_status.sh sees the end).
LAUNCH=$(cat <<EOF
#!/bin/bash
s=\$(date +%s)
fail() { echo "launch failed: \$1"; echo "97 \$s \$(date +%s)" > $D/runs/$RID.rc; exit 97; }
mkdir -p /NAS/SJ /login2-data/leesangjun/SJ || fail mkdir
mount --bind $D/nas /NAS/SJ && mount --bind $D/nas /login2-data/leesangjun/SJ || fail "bind nas"
if [ -d $GS15_ROOT/models ]; then mount --bind $GS15_ROOT/models $GS15_ROOT/models && mount -o remount,bind,ro $GS15_ROOT/models || fail "bind models"; fi
for x in $D/ssd/*/; do [ -d "\$x" ] || continue; t=/SSD/\$(basename "\$x"); mkdir -p "\$t" && mount --bind "\${x%/}" "\$t" && mount -o remount,bind,ro "\$t" || fail "bind \$t"; done
exec setpriv --reuid ${GS15_UIDGID%:*} --regid ${GS15_UIDGID#*:} --clear-groups bash -c 'echo \$\$ > $D/runs/$RID.pid; exec bash $D/runs/$RID.sh > $LOGC 2>&1'
EOF
)
# remote launcher: checks, writes runs/<run_id>.sh, starts the run (one ssh call)
out=$(gs15 bash -s <<EOF
set -u
[ -d $D/nas/actquant/$T ] || { echo "not pushed: $D/nas/actquant/$T (run push.sh $E)"; exit 3; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "missing image $IMG (build_images.sh)"; exit 3; }
docker ps -a --format '{{.Names}}' | grep -qx '$OLD' && { echo "container $OLD exists (status.sh / clean.sh)"; exit 3; }
if [ $STACK = tf5 ] && [ -s $D/runs/$RID.pid ] && [ ! -f $D/runs/$RID.rc ]; then
  p=\$(cat $D/runs/$RID.pid)
  docker exec -u $GS15_UIDGID $GS15_MAIN sh -c "tr '\\\\0' '\\\\n' < /proc/\$p/environ 2>/dev/null | grep -qx AQRL_RUN=$RID" 2>/dev/null \
    && { echo "run $RID still runs in $GS15_MAIN (pid \$p)"; exit 3; }
fi
if [ "${GS15_ALLOW_BUSY:-0}" != 1 ]; then
busy=\$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
for g in \$(echo $GPUS | tr , ' '); do
  read -r u m < <(nvidia-smi -i \$g --query-gpu=uuid,memory.used --format=csv,noheader,nounits | tr -d ,)
  if echo "\$busy" | grep -qx "\$u" || [ "\$m" -ge 1024 ]; then echo "gpu \$g is in use (\$m MiB); pick from free_gpus.sh"; exit 4; fi
done
fi
mkdir -p $D/runs $D/home $D/nas/actquant/rloop/experiments/$E/results/logs
rm -f $D/runs/$RID.rc $D/runs/$RID.pid
cat > $D/runs/$RID.sh <<'RUNEOF'
$RUNSH
RUNEOF
if [ $STACK = tf5 ]; then
  cat > $D/runs/$RID.launch <<'RUNEOF'
$LAUNCH
RUNEOF
  : > $D/runs/$RID.launch.log; : > $LOGH   # made by eco_user: root only appends, the run (eco_user) writes the log
  st=\$(docker inspect -f '{{.State.Status}}' $GS15_MAIN 2>/dev/null)
  if [ -z "\$st" ]; then
    docker run -d --name $GS15_MAIN --init --restart unless-stopped --gpus all --ipc=host \
      --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
      -v $GS15_ROOT:$GS15_ROOT -v /SSD/huggingface:/SSD/huggingface:ro \
      $IMG sleep infinity > /dev/null || docker inspect $GS15_MAIN > /dev/null 2>&1 || { echo "cannot create $GS15_MAIN"; exit 5; }
    echo "created $GS15_MAIN"
  elif [ "\$st" != running ]; then
    docker start $GS15_MAIN > /dev/null || { echo "cannot start $GS15_MAIN (\$st)"; exit 5; }
  fi
  docker exec -d -u 0 -w / -e CUDA_VISIBLE_DEVICES=$GPUS -e GS15_GPUS=$GPUS -e AQRL_EXP=$E -e AQRL_RUN=$RID \
    -e HOME=$D/home -e USER=eco_user -e HF_HOME=$D/home/hf -e TRITON_CACHE_DIR=$D/home/triton \
    -e TORCHINDUCTOR_CACHE_DIR=$D/home/inductor -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
    $GS15_MAIN unshare -m --propagation private bash -c "bash $D/runs/$RID.launch >> $D/runs/$RID.launch.log 2>&1" || exit 5
  for i in \$(seq 30); do [ -s $D/runs/$RID.pid ] || [ -f $D/runs/$RID.rc ] && break; sleep 0.5; done
  [ -s $D/runs/$RID.pid ] || { echo "no pid after 15 s:"; cat $D/runs/$RID.launch.log; exit 6; }
  echo "started pid \$(cat $D/runs/$RID.pid)"
else
models=""; [ -d $GS15_ROOT/models ] && models="-v $GS15_ROOT/models:$GS15_ROOT/models:ro"
extra=""; for s in $D/ssd/*/; do [ -d "\$s" ] && extra="\$extra -v \${s%/}:/SSD/\$(basename \$s):ro"; done
docker run -d --name $NAME --gpus '"device=$GPUS"' --cpus $((4 * N)) --ipc=host --user $GS15_UIDGID \
  -e HOME=$D/home -e USER=eco_user -e HF_HOME=$D/home/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR=$D/home/triton -e TORCHINDUCTOR_CACHE_DIR=$D/home/inductor -e PYTHONUNBUFFERED=1 -e GS15_GPUS=$GPUS \
  -v $D:$D -v $D/nas:/NAS/SJ -v $D/nas:/login2-data/leesangjun/SJ \
  -v /SSD/huggingface:/SSD/huggingface:ro \$models \$extra \
  $IMG bash -c "bash $D/runs/$RID.sh > $LOGC 2>&1" > /dev/null || exit 5
echo "started \$(docker inspect -f '{{.State.Status}}' $NAME)"
fi
EOF
); rc=$?
echo "$out"
[ $rc = 0 ] || { echo "launch failed (rc $rc)" >&2; exit $rc; }
echo "where: ssh:gs15:gpu$GPUS"
echo "container: $NAME"
PID=$(echo "$out" | sed -n 's/^started pid \([0-9]*\)$/\1/p'); PIDF=""; [ -n "$PID" ] && PIDF="\"pid\": $PID, "
printf '{"run_id": "%s", "exp": "%s", "event": "launch", "launched": "%s", "where": "ssh:gs15:gpu%s", "host": "gs15", %s"container": "%s", "gpus": %d, "gpu_ids": "%s", "gpu_type": "%s", "stack": "%s", "image": "%s", "log": "experiments/%s/results/logs/%s.log", "cmd": %s, "status": "running"}\n' \
  "$RID" "$E" "$(date -Is)" "$GPUS" "$PIDF" "$NAME" "$N" "$GPUS" "$GS15_GPU_TYPE" "$STACK" "$IMG" "$E" "$RID" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$CMD")"
