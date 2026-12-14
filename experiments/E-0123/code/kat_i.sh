# known-answer (i): rebuild disabled == the existing arm (E-0121 run121.py, unchanged) on 3 requests, same seeds. kv PK, state SPK, cap 112 MB.
# A = old code (E-0121/code/run121.py), B = run123.py --rebuild 0 (engine defaults), C = run123.py --rebuild 0 --sync 1 (async scheduling off, as the rebuild arm).
mkdir -p logs ki/A ki/B ki/C
COM="--kv PK --state SPK --mb 112 --items items/dev123.json --ids-file items/ids3.json --k 0 --cap 16384 --max-seqs 8 --util 0.6 --res code/reservation.json"
python -u /SSD/actquant_rloop/E-0121/code/run121.py $COM --out ki/A --tag PK-SPK > logs/ki_A.log 2>&1; echo "A rc $?"
python -u code/run123.py $COM --out ki/B --tag PK-SPK > logs/ki_B.log 2>&1; echo "B rc $?"
python -u code/run123.py $COM --sync 1 --out ki/C --tag PK-SPK > logs/ki_C.log 2>&1; echo "C rc $?"
python - <<'P'
import json
def rows(d): return {json.loads(l)['id']: json.loads(l) for l in open(f'ki/{d}/PK-SPK_pm.jsonl')}
A, B, C = rows('A'), rows('B'), rows('C')
for i in sorted(A):
    for nm, X in (('B', B), ('C', C)):
        if i not in X: print('KAT_I', i, nm, 'missing'); continue
        a, b = A[i]['gen_ids'], X[i]['gen_ids']; n = min(len(a), len(b)); d = next((k for k in range(n) if a[k] != b[k]), None)
        print('KAT_I', i, 'A_len', len(a), nm + '_len', len(b), 'equal', a == b, 'first_diff', d)
P
