#!/bin/bash
# run.sh <E> <run_id> <gpu_ids> <stack> "<cmd>" — start <cmd> detached on gs15 in container aqrl_<E>_<run_id>.
#   gpu_ids  host GPU ids, comma-separated (take them from free_gpus.sh); the launch refuses a GPU that has a process or
#            >= 1 GB used. Inside the container they are cuda:0..n-1 (CUDA_VISIBLE_DEVICES is not needed).
#   stack    tf4 = image actquant:tf4-gs15 (torch 2.7.1 cu128 + transformers 4.51.3, cwd /NAS/SJ/actquant/search) or
#            tf5 = image actquant:tf5-gs15 (torch 2.11 cu128 + transformers 5.26.0, cwd /NAS/SJ/actquant/search_tf5);
#            env TREE=<tree> overrides the cwd. Both images are built on gs15 by build_images.sh.
#   cmd      bash, run from that cwd. Cluster paths work: /NAS/SJ and /login2-data/leesangjun/SJ are the experiment's pushed
#            mirror (push.sh), /SSD/huggingface is gs15's model store (read-only), /SSD/actquant_rloop/models our copies.
# User eco_user (1001) inside the container (every file stays removable without root), 4 CPUs per GPU, HF offline.
# The run log is experiments/<E>/results/logs/<run_id>.log (pull.sh brings it back); it starts with
# "START <epoch> gs15 GPUS=<ids>" and ends with "EXIT <rc> <epoch>"; the exit code also goes to runs/<run_id>.rc on gs15,
# which process/site_status.sh reads. Nothing is written on the cluster: append the printed launch line to jobs.jsonl.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
[ $# -eq 5 ] || { sed -n '2,14p' "$0"; exit 2; }
E=$1; RID=$2; GPUS=$3; STACK=$4; CMD=$5; check_exp "$E"
[[ "$RID" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad run_id" >&2; exit 2; }
[[ "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || { echo "bad gpu_ids '$GPUS'" >&2; exit 2; }
case "$STACK" in tf4) T=${TREE:-search}; IMG=$GS15_IMAGE_tf4;; tf5) T=${TREE:-search_tf5}; IMG=$GS15_IMAGE_tf5;; *) echo "stack must be tf4 or tf5" >&2; exit 2;; esac
D=$GS15_ROOT/$E; NAME=aqrl_${E}_${RID}; N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
LOGC=/NAS/SJ/actquant/rloop/experiments/$E/results/logs/$RID.log
RUNSH=$(cat <<EOF
#!/bin/bash
cd /NAS/SJ/actquant/$T || exit 98
s=\$(date +%s); echo "START \$s gs15 GPUS=$GPUS container=$NAME stack=$STACK"
$CMD
rc=\$?; e=\$(date +%s); echo "EXIT \$rc \$e"
echo "\$rc \$s \$e" > $D/runs/$RID.rc
exit \$rc
EOF
)
# remote launcher: checks, writes runs/<run_id>.sh, starts the container (one ssh call)
gs15 bash -s <<EOF
set -u
[ -d $D/nas/actquant/$T ] || { echo "not pushed: $D/nas/actquant/$T (run push.sh $E)"; exit 3; }
docker image inspect $IMG > /dev/null 2>&1 || { echo "missing image $IMG (build_images.sh)"; exit 3; }
docker ps -a --format '{{.Names}}' | grep -qx '$NAME' && { echo "container $NAME exists (status.sh / clean.sh)"; exit 3; }
busy=\$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
for g in \$(echo $GPUS | tr , ' '); do
  read -r u m < <(nvidia-smi -i \$g --query-gpu=uuid,memory.used --format=csv,noheader,nounits | tr -d ,)
  if echo "\$busy" | grep -qx "\$u" || [ "\$m" -ge 1024 ]; then echo "gpu \$g is in use (\$m MiB); pick from free_gpus.sh"; exit 4; fi
done
mkdir -p $D/runs $D/home $D/nas/actquant/rloop/experiments/$E/results/logs
rm -f $D/runs/$RID.rc
cat > $D/runs/$RID.sh <<'RUNEOF'
$RUNSH
RUNEOF
models=""; [ -d $GS15_ROOT/models ] && models="-v $GS15_ROOT/models:$GS15_ROOT/models:ro"
extra=""; for s in $D/ssd/*/; do [ -d "\$s" ] && extra="\$extra -v \${s%/}:/SSD/\$(basename \$s):ro"; done
docker run -d --name $NAME --gpus '"device=$GPUS"' --cpus $((4 * N)) --ipc=host --user $GS15_UIDGID \
  -e HOME=$D/home -e USER=eco_user -e HF_HOME=$D/home/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR=$D/home/triton -e TORCHINDUCTOR_CACHE_DIR=$D/home/inductor -e PYTHONUNBUFFERED=1 -e GS15_GPUS=$GPUS \
  -v $D:$D -v $D/nas:/NAS/SJ -v $D/nas:/login2-data/leesangjun/SJ \
  -v /SSD/huggingface:/SSD/huggingface:ro \$models \$extra \
  $IMG bash -c "bash $D/runs/$RID.sh > $LOGC 2>&1" > /dev/null || exit 5
echo "started \$(docker inspect -f '{{.State.Status}}' $NAME)"
EOF
rc=$?
[ $rc = 0 ] || { echo "launch failed (rc $rc)" >&2; exit $rc; }
echo "where: ssh:gs15:gpu$GPUS"
echo "container: $NAME"
printf '{"run_id": "%s", "exp": "%s", "event": "launch", "launched": "%s", "where": "ssh:gs15:gpu%s", "container": "%s", "gpus": %d, "gpu_ids": "%s", "gpu_type": "%s", "stack": "%s", "image": "%s", "log": "experiments/%s/results/logs/%s.log", "cmd": %s, "status": "running"}\n' \
  "$RID" "$E" "$(date -Is)" "$GPUS" "$NAME" "$N" "$GPUS" "$GS15_GPU_TYPE" "$STACK" "$IMG" "$E" "$RID" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$CMD")"
