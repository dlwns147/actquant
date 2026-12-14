"""E-0118 p7 task selection from the A0 screen (rule in results/p7/rules.md, written before the screen rows existed):
add every candidate with A0 screen accuracy in [30, 90] %; > 3 -> the 3 closest to 60 %; < 2 -> fill to 2 with the candidates closest to the
band (ties -> lower accuracy).  python3 select118p7.py <screen per_unit.jsonl> <out.json>  (prints markdown; last line = the added tasks)"""
import collections, json, sys
pu, outf = sys.argv[1:3]
acc = collections.defaultdict(list)
for l in open(pu):
    r = json.loads(l); acc[r['task']].append(r['score'])
A = {t: 100 * sum(v) / len(v) for t, v in acc.items()}
dist = lambda a: 0 if 30 <= a <= 90 else (30 - a if a < 30 else a - 90)
inb = sorted([t for t in A if dist(A[t]) == 0], key=lambda t: (abs(A[t] - 60), A[t]))
pick = inb[:3]
if len(pick) < 2:
    rest = sorted([t for t in A if t not in pick], key=lambda t: (dist(A[t]), A[t]))
    pick += rest[:2 - len(pick)]
print('| task | n | A0 screen accuracy (%) | in [30, 90] | picked |'); print('|---|---|---|---|---|')
for t in sorted(A): print(f'| {t} | {len(acc[t])} | {A[t]:.1f} | {"yes" if dist(A[t]) == 0 else "no"} | {"yes" if t in pick else ""} |')
json.dump(dict(acc=A, n={t: len(v) for t, v in acc.items()}, picked=pick, in_band=inb), open(outf, 'w'), indent=1)
print(','.join(pick))
