#!/bin/bash
# E-0118 p6b finisher (gs15 run; replaces post118p6.sh, which was for the H200 chains).  Each step prints a line; the dispatcher prints one per 60 s poll.
#  1. python3 p6disp.py 14: teacher + JSD cells on gs15 GPUs 0 / 5 / 7 until the queue is empty or the 14 GPU-h budget stops it.
#  2. copies the teacher and cell files (.pt, .json, .npz) gs15 p6/gs15 -> /data-store1/.../E-0118/p6/gs15 (sha256 checked), and the p6 logs
#     to results/p6/logs/.
#  3. smoke check (chk118p6 smoke, from the smoke files) -> results/p6/smoke_check.txt; known-answer pairs -> results/p6/known_answer.txt.
#  4. ana118p6 -> results/p6/ana118p6.json + results/probes/p6_tables.md (accuracy rows of p1, p2, p3, p5).
#  5. removes temp files: gs15 p6/ (smoke, cell kernel-plan copies, cells / teacher after the copy, traces, e67 copy) and E-0118 triton /
#     vllm caches when no E-0118 job runs; /data-store1 p6/h200 (failed H200 run: empty dirs, lock, SMOKE_FAIL, chains.json) and p6/e67.
#  usage (from the project root): bash experiments/E-0118/code/post118p6g.sh
set -u
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0118; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0118; G=/SSD/actquant_rloop/E-0118
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"; RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none"
python3 -u $X/code/p6disp.py 14
mkdir -p $A/p6/gs15/cells $X/results/p6/logs $X/results/probes
rsync -a --exclude 'e67_*' -e "$RS" gs02-gs15:$G/p6/gs15/teacher_A0.* gs02-gs15:$G/p6/gs15/smoke gs02-gs15:$G/p6/gs15/cells $A/p6/gs15/ && echo "[post118p6g] copied to $A/p6/gs15"
L=$( (cd $A/p6/gs15 && sha256sum teacher_A0.* cells/*) | sort -k2); R=$($SSH "cd $G/p6/gs15 && sha256sum teacher_A0.* cells/*.pt cells/*.json cells/*.npz" | sort -k2)
if [ "$L" = "$R" ]; then COPY_OK=1; echo "[post118p6g] sha256 of $(echo "$L" | wc -l) files match"; else COPY_OK=0; echo "[post118p6g] sha256 MISMATCH -> gs15 files kept"; fi
rsync -a -e "$RS" gs02-gs15:$G/logs/E-0118-p6b-*.log gs02-gs15:$G/logs/p6smoke_*.log $X/results/p6/logs/ 2>/dev/null; cp $A/logs/p6smoke_T.log $X/results/p6/logs/h200_p6smoke_T.log 2>/dev/null
python3 $X/code/chk118p6.py smoke $A/p6/gs15/smoke/T.pt $A/p6/gs15/smoke/A0.pt $A/p6/gs15/smoke/PK80.pt $A/p6/gs15/smoke/S20_80.pt $A/p6/gs15/smoke/SPK80.pt > $X/results/p6/smoke_check.txt 2>&1; tail -1 $X/results/p6/smoke_check.txt
: > $X/results/p6/known_answer.txt
for p in "ALL32f_m128 PK_m128" "PKref_m192 PK_m192"; do set -- $p; [ -e $A/p6/gs15/cells/$1.json ] && [ -e $A/p6/gs15/cells/$2.json ] && python3 $X/code/chk118p6.py pair $A/p6/gs15/cells/$1.pt $A/p6/gs15/cells/$2.pt 1e-6 2>&1 | tail -2 | tee -a $X/results/p6/known_answer.txt; done
PU=$X/results/gs15/pilot/per_unit.jsonl,$X/results/gs15/pilot2/per_unit.jsonl,$X/results/gs15/pilot3/per_unit.jsonl,$X/results/gs15/pilot5/per_unit.jsonl
python3 $X/code/ana118p6.py $A/p6/gs15 $A/p6/gs15/teacher_A0.pt $PU $X/results/p6/ana118p6.json $X/results/probes/p6_tables.md | cut -c1-800 && echo "[post118p6g] tables -> results/probes/p6_tables.md"
python3 -c "
import json; t=0; n=0
for l in open('$X/jobs.jsonl'):
    r=json.loads(l)
    if r.get('run_id','').startswith('E-0118-p6b-') and r.get('event')=='end': t+=(r['end']-r['start'])/3600; n+=1
print(f'[post118p6g] E-0118-p6b jobs ended {n}, GPU-h {t:.2f}')" | tee $X/results/p6/gpu_h.txt
if [ $COPY_OK = 1 ]; then $SSH "rm -rf $G/p6" && echo "[post118p6g] gs15 p6/ removed (copies verified in $A/p6/gs15)"; fi
OPEN=$(python3 -c "
import json,subprocess; s=set(); e=set()
for l in open('$X/jobs.jsonl'):
    try: r=json.loads(l)
    except Exception: continue
    if r.get('run_id','').startswith('E-0118-') and 'p7' not in r['run_id']: (s if r.get('event')=='submitted' and 'pid' in r else e if r.get('event')=='end' else set()).add(r['run_id'])
print(len(s-e))")
if [ "$OPEN" = 0 ]; then $SSH "rm -rf $G/triton $G/vllm_cache" && echo "[post118p6g] gs15 E-0118 triton / vllm caches removed"; else echo "[post118p6g] $OPEN E-0118 gs15 jobs still open -> caches kept"; fi
rm -rf $A/p6/gs15/cells/e67_* $A/p6/gs15/smoke $A/p6/h200 $A/p6/e67 && echo "[post118p6g] /data-store1 temp removed (smoke outputs, H200 leftovers, e67 copy)"
echo "[post118p6g] done $(date -Is)"
