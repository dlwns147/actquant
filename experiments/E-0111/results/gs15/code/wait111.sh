#!/bin/bash
# E-0111 exec_2 deferred launcher (runs inside aqrl_main, no GPU): waits for the 4 screen shards, runs select111 (tf5 env), writes the exec_1 id list
# and the pmcheck ids, then launches one production chain per screen GPU through job111.sh (launch lines -> $X111/jobs.jsonl, as x111.sh writes them).
set -u; X111=/SSD/actquant_rloop/E-0111; C=$X111/code; cd $X111
while true; do
  n=$(ls $X111/screen/done_* 2>/dev/null | wc -l); [ "$n" -ge 4 ] && break
  if grep -l "^EXIT [1-9]" $X111/logs/E-0111-screen-*.log >/dev/null 2>&1; then echo "WAIT111 screen failed"; exit 1; fi
  sleep 60
done
sleep 30
( source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; export PYTHONPATH=$C:$PYTHONPATH; cd $TF5; python $C/select111.py $X111 ) > $X111/logs/select111.log 2>&1 || { echo "WAIT111 select failed"; exit 1; }
python3 - <<'PY'
import json, glob
X = '/SSD/actquant_rloop/E-0111'
ids = sorted({json.loads(l)['id'] for f in glob.glob(f'{X}/prod/K3S5_*.jsonl') for l in open(f)})
json.dump(ids, open(f'{X}/items/exec1_ids.json', 'w'))
cov = json.load(open(f'{X}/items/cov111.json'))
m = sorted([i for i in ids if i.startswith('math|') and 12288 <= cov.get(i, {}).get('a0_len', 0) < 16384], key=lambda i: -cov[i]['a0_len'])[:2]
json.dump(m, open(f'{X}/items/pmcheck_ids.json', 'w')); print('exec1 ids', len(ids), 'pmcheck', m)
PY
L() {   # run_id gpu cmd
  rev=$(cd $X111 && find code -type f | grep -v __pycache__ | sort | xargs sha256sum | sha256sum | cut -c1-16)
  python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0111",event="launch",launched=a[2],where="gs15:aqrl_main",host="gs15",gpus=1,gpu_ids=a[3],gpu_type="RTXPro6000",log="gs15:/SSD/actquant_rloop/E-0111/logs/"+a[1]+".log",cmd=a[4],code_rev=a[5],status="running",note="launched by wait111.sh (deferred, exec_2)")))' "$1" "$(date -Is)" "$2" "$3" "$rev" >> $X111/jobs.jsonl
  bash $C/job111.sh "$1" "$2" "$3"
}
L E-0111-p2-K3S5-PK 0 'bash $E111C/prod111b.sh K3S5 PK'
L E-0111-p2-K2-LSPe1 1 'bash $E111C/prod111b.sh K2 LSPpm_e1'
L E-0111-p2-LS 2 'bash $E111C/prod111b.sh LS'
L E-0111-p2-LSPpm 4 'bash $E111C/prod111b.sh pmcheck LSPpm'
echo "WAIT111 launched"
