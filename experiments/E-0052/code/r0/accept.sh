#!/bin/bash
# E-0052 acceptance (1)-(4) of the single-container gs15 tools in code/gs15 (run from the project root).
set -u
P=/login2-data/leesangjun/SJ/actquant/rloop; X=$P/experiments/E-0052; T=$X/code/gs15; J=$X/jobs.jsonl
source $T/common.sh; D=$GS15_ROOT/E-0052
cd $P
echo "== push code/ (no code tree: runs use TREE=rloop)"
gs15 "mkdir -p $D/nas/actquant/rloop/experiments/E-0052/results/logs $D/runs $D/home" || exit 1
rsync -a -e "$GS15_RSYNC_SSH" --delete $X/code/ $GS15_HOST:$D/nas/actquant/rloop/experiments/E-0052/code/ || exit 1
echo "== before: containers / gpu procs"
gs15 "docker ps --format '{{.Names}} {{.Status}}' | grep aqrl_; nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader; nvidia-smi --query-gpu=index,uuid --format=csv,noheader" | tee $X/results/tmp/before.txt
echo "== simulated old per-run container (layout of the old run.sh, no GPU)"
echo '{"run_id": "E-0052-acc2-old", "exp": "E-0052", "event": "launch", "where": "ssh:gs15", "host": "gs15", "container": "aqrl_E-0052_E-0052-acc2-old", "gpus": 0, "gpu_ids": "", "gpu_type": "cpu", "log": "experiments/E-0052/results/logs/E-0052-acc2-old.log", "cmd": "sleep 75 (simulated old-style container)", "status": "running"}' >> $J
gs15 "printf '#!/bin/bash\ns=\$(date +%%s); echo START \$s gs15 old-style; sleep 75; e=\$(date +%%s); echo EXIT 0 \$e; echo \"0 \$s \$e\" > $D/runs/E-0052-acc2-old.rc\n' > $D/runs/E-0052-acc2-old.sh; docker run -d --name aqrl_E-0052_E-0052-acc2-old --user $GS15_UIDGID -v $D:$D -v $D/nas:/NAS/SJ $GS15_IMAGE bash -c 'bash $D/runs/E-0052-acc2-old.sh > /NAS/SJ/actquant/rloop/experiments/E-0052/results/logs/E-0052-acc2-old.log 2>&1'"
echo '{"run_id": "E-0052-acc2-old", "event": "submitted", "host": "gs15"}' >> $J
launch() { # rid gpu cmd
  echo "{\"run_id\": \"$1\", \"exp\": \"E-0052\", \"event\": \"launch\", \"where\": \"ssh:gs15:gpu$2\", \"host\": \"gs15\", \"container\": \"aqrl_main\", \"gpus\": 1, \"gpu_ids\": \"$2\", \"gpu_type\": \"RTXPro6000\", \"log\": \"experiments/E-0052/results/logs/$1.log\", \"cmd\": \"$3\", \"code_rev\": \"$CODEREV\", \"note\": \"GS15_ALLOW_BUSY=1: tiny matmul on a GPU E-0050 uses (brief)\", \"status\": \"running\"}" >> $J
  out=$(GS15_ALLOW_BUSY=1 TREE=rloop bash $T/run.sh E-0052 $1 $2 tf5 "$3"); rc=$?; echo "$out"
  pid=$(echo "$out" | sed -n 's/^started pid //p')
  echo "{\"run_id\": \"$1\", \"event\": \"submitted\", \"pid\": ${pid:-null}, \"host\": \"gs15\", \"launcher_rc\": $rc}" >> $J
}
CODEREV=$(cd $X && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
echo "== (1) two concurrent runs in aqrl_main + one long run for (3)"
launch E-0052-acc2-a 4 "python3 experiments/E-0052/code/probe.py; sleep 40; exit 0"
launch E-0052-acc2-b 0 "python3 experiments/E-0052/code/probe.py; sleep 40; exit 3"
launch E-0052-acc2-c 4 "sleep 900"
sleep 20
echo "== status while running"; bash $T/status.sh E-0052; for r in a b c old; do bash $T/status.sh E-0052 E-0052-acc2-$r; done
echo "== processes in aqrl_main (all experiments)"; gs15 "docker top aqrl_main -o pid,user,args"
echo "== clean.sh while old-style container runs (expect refusal)"; bash $T/clean.sh E-0052; echo "clean rc $?"
echo "== wait for a, b"
for i in $(seq 30); do n=$(gs15 "ls $D/runs/E-0052-acc2-a.rc $D/runs/E-0052-acc2-b.rc 2>/dev/null | wc -l"); [ "$n" = 2 ] && break; sleep 5; done
echo "== (2) site_status.sh (new)"; bash $X/code/site_status.sh
echo "== pull"; bash $T/pull.sh E-0052
for r in a b; do echo "--- log $r"; cat $X/results/logs/E-0052-acc2-$r.log; done
echo "== (4) old per-run containers of other experiments (read only)"
bash $T/status.sh E-0050 E-0050-full-s0; bash $T/status.sh E-0051 E-0051-unit3-cpu; TAIL=2 bash $T/status.sh E-0050 | head -20
echo "== wait for old-style container end"
for i in $(seq 30); do s=$(gs15 "docker inspect -f '{{.State.Status}}' aqrl_E-0052_E-0052-acc2-old 2>&1"); case "$s" in exited|*'No such'*) echo "old-style: $s"; break;; esac; sleep 5; done
bash $T/status.sh E-0052 E-0052-acc2-old; bash $T/pull.sh E-0052
echo "== (3) clean.sh E-0052"; bash $T/clean.sh E-0052; echo "clean rc $?"
echo "== after"
gs15 "docker ps --format '{{.Names}} {{.Status}}' | grep aqrl_; docker top aqrl_main -o pid,user,args; ls -d $D 2>&1; ls $GS15_ROOT; nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader" | tee $X/results/tmp/after.txt
bash $T/status.sh E-0052
echo "== site_status after clean"; bash $X/code/site_status.sh
