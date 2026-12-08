#!/bin/bash
# build_images.sh <E> <stack...> — build the project images ON gs15 with `docker build` (D-025), detached (nohup), one per
# stack: tf4 -> actquant:tf4-gs15 (docker/tf4/Dockerfile, KIVI from search/), tf5 -> actquant:tf5-gs15 (docker/tf5/Dockerfile,
# KIVI from search_tf5/). Images only: no tar files. The base image is pulled by docker build if missing.
# Build context: /SSD/actquant_rloop/<E>/build/<stack>/ (removed when the build ends).
# Log: /SSD/actquant_rloop/<E>/logs/build_<stack>.log (START / EXIT stamps, then pip freeze + kivi build log of the image);
# end: /SSD/actquant_rloop/<E>/runs/<E>-build-<stack>.rc ("<rc> <start> <end>"), which process/site_status.sh reports.
# Refuses a stack whose image already exists (docker rmi it first to rebuild) or whose build is still running.
set -u -o pipefail
source "$(dirname "$0")/common.sh"
E=${1:?usage: build_images.sh <E> <tf4|tf5>...}; shift; check_exp "$E"
D=$GS15_ROOT/$E; HERE=$(cd "$(dirname "$0")" && pwd)
for st in "$@"; do
  case $st in tf4) K=search;; tf5) K=search_tf5;; *) echo "stack must be tf4 or tf5" >&2; exit 2;; esac
  IMG=actquant:$st-gs15; RID=$E-build-$st; C=$D/build/$st
  gs15 "docker image inspect $IMG > /dev/null 2>&1 && { echo '$IMG exists'; exit 3; }
        [ -f $D/build/$st.pid ] && kill -0 \$(cat $D/build/$st.pid) 2>/dev/null && { echo 'build $st running'; exit 3; }
        mkdir -p $C/kivi_src $D/logs $D/runs" || exit 1
  R() { rsync -a -e "$GS15_RSYNC_SSH" "$@"; }
  R "$HERE/docker/$st/Dockerfile" "$GS15_HOST:$C/" && R "$SJ/actquant/$K/quant/kivi_utils/setup.py" "$GS15_HOST:$C/kivi_src/" \
    && R --exclude=__pycache__ "$SJ/actquant/$K/quant/kivi_utils/csrc" "$GS15_HOST:$C/kivi_src/" || exit 1
  gs15 bash -s <<EOF
set -u
cat > $D/build/$st.sh <<'B'
s=\$(date +%s); echo "START \$s gs15 build $IMG"
docker build --network host --progress=plain -t $IMG $C; rc=\$?
if [ \$rc = 0 ]; then
  docker image inspect $IMG --format 'IMAGE {{.Id}} {{.Size}}'
  echo '--- pip freeze'; docker run --rm $IMG bash -c 'cat /opt/pip_freeze_*.txt'
  echo '--- kivi build log (tail)'; docker run --rm $IMG tail -n 30 /opt/kivi_build.log
fi
rm -rf $C; e=\$(date +%s); echo "EXIT \$rc \$e"; echo "\$rc \$s \$e" > $D/runs/$RID.rc; rm -f $D/build/$st.pid
B
rm -f $D/runs/$RID.rc
nohup bash $D/build/$st.sh > $D/logs/build_$st.log 2>&1 < /dev/null &
echo \$! > $D/build/$st.pid
echo "started build $st pid \$(cat $D/build/$st.pid) log $D/logs/build_$st.log"
EOF
done
