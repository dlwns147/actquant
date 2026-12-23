#!/bin/bash
# run191c.sh (step 1b) JOB...: E-0191 h / r swap; per job two processes (A, B) on ONE GPU, specs/JOB.json -> out/mix/JOB.{jsonl,A.npz,B.npz}. In the tf5 container (sjobcmd191.sh), cwd E-0191.
# If either process fails the other is killed and the script exits 1. csmoke | c{0,1}_{0..5}
set -u; cd /SSD/actquant_rloop/E-0191; mkdir -p out/mix logs; C=/SSD/actquant_rloop/work/rloop/experiments/E-0191/code; [ "$E170_DM" = 1 ] || exit 2
export E190_LAM=32 GLOO_SOCKET_IFNAME=lo; T0=${TRITON_CACHE_DIR:-/tmp/triton_191}; PIDS=
trap 'kill $PIDS 2>/dev/null; exit 143' TERM INT
plan() { case $1 in HX1017) echo /SSD/actquant_rloop/E-0183/plans/HX1017.pt;; DB7) echo /SSD/actquant_rloop/E-0189/plans/DB7.pt;; *) echo /none;; esac; }
for x in "$@"; do S=specs/$x.json; O=out/mix/$x; rm -f $O.jsonl $O.[AB].npz $O.[AB].info.json
  read -r MF PA PB PORT < <(python3 -c "import json,socket; s=json.load(open('$S')); k=socket.socket(); k.bind(('127.0.0.1',0)); print(len(s['rows']), s['plans']['A'], s['plans']['B'], k.getsockname()[1])") || exit 2
  export E93_MF=$MF; PIDS=
  for r in A B; do P=$PA; [ $r = B ] && P=$PB
    E168_PLAN=$(plan $P) TRITON_CACHE_DIR=${T0}_$r python -u $C/br191c.py --spec $S --out $O --role $r --init tcp://127.0.0.1:$PORT > logs/$x.$r.log 2>&1 & PIDS="$PIDS $!"; done
  bad=0; for i in 1 2; do wait -n $PIDS 2>/dev/null; rc=$?; [ $rc = 0 ] || { [ $bad = 0 ] && echo "$x: a process ended with rc $rc, stopping the other"; bad=1; kill $PIDS 2>/dev/null; sleep 5; kill -9 $PIDS 2>/dev/null; break; }; done; wait
  for r in A B; do [ -s $O.$r.info.json ] && [ -s $O.$r.npz ] || bad=1; done; [ -s $O.jsonl ] || bad=1
  [ $bad = 0 ] || { for r in A B; do echo "== $r"; tail -n 20 logs/$x.$r.log | cut -c1-600; done; exit 1; }
  grep -ah "done {" logs/$x.[AB].log | cut -c1-900; echo "$x ok"; PIDS=; done
