#!/bin/bash
# E-0062 full run: launch.sh <gpu list, e.g. 3 or 3,4,5>
# One detached job per listed GPU (code/job.sh: rules 4-6, jobs.jsonl launch / submitted / end lines). Every job runs
# code/score62.py over the registered configuration list (results/inputs/cfgs.json: FP16 + the 42 E-0022 configs, 43) on the
# 6 tasks x 100 P1 items, as a shared work queue: a config is claimed by one job (raw/claims/<cfg>), so the GPUs split the
# configs into disjoint shards and a GPU added later (re-run launch.sh with the new GPU ids) takes only unclaimed configs.
# Resumable: done items / J are skipped. Before launching, claims whose owner run id already has an end line in jobs.jsonl are
# cleared (a dead job's configs go back to the queue; liveness is read from jobs.jsonl, never from kill -0).
# Refuses a GPU that has a compute process or >= 1 GB used. Raw rows: /SSD/actquant_rloop/E-0062/raw (asset dir, > 50 MB total).
set -eu
E=/SSD/actquant_rloop/work/rloop/experiments/E-0062; A=/SSD/actquant_rloop/E-0062; RAW=$A/raw
[ $# -ge 1 ] || { echo "usage: launch.sh <gpu ids comma-separated>"; exit 2; }
for t in json_kv kilt_nq kilt_triviaqa kilt_hotpotqa icl_banking77 icl_clinic150; do
  python3 -c "import json,sys; d=json.load(open('$E/results/sanity/prompt_$t.json')); sys.exit(0 if d['ok'] else 1)" || { echo "panel $t not ok"; exit 2; }
done
mkdir -p $RAW/claims
python3 - $E/jobs.jsonl $RAW/claims <<'PY'
import json, os, shutil, sys
ended = set()
for x in open(sys.argv[1]):
    try: r = json.loads(x)
    except Exception: continue
    if r.get('status') in ('done', 'failed', 'abandoned') and 'rc' in r: ended.add(r['run_id'])
for c in os.listdir(sys.argv[2]):
    d = os.path.join(sys.argv[2], c)
    try: own = json.load(open(f'{d}/owner.json'))['run_id']
    except Exception: own = None
    if own is None or own in ended: shutil.rmtree(d); print(f'cleared claim {c} (owner {own} ended)')
PY
BUSY=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
TS=$(date +%m%d%H%M)
for g in ${1//,/ }; do
  read -r mem uuid < <(nvidia-smi --query-gpu=memory.used,uuid --format=csv,noheader,nounits -i $g | tr -d ',')
  if [ "$mem" -ge 1024 ] || grep -q "$uuid" <<<"$BUSY"; then echo "GPU $g busy ($mem MiB): skipped"; continue; fi
  RID=E-0062-full-g$g-$TS
  bash $E/code/job.sh $RID $g python3 -u $E/code/score62.py --cfgs $E/results/inputs/cfgs.json --panel_dir $A --m 100 --out $RAW --run_id $RID
done
