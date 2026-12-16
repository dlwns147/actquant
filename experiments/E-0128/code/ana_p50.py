"""E-0128 p50 analysis (container, cwd E-0128, env128g): accuracy G / D / DG x state budget {6,7,9.09,12,15} MB, K3 KV, seeds 6-9; paired (item-clustered, 120 items) DG-G, D-G, DG-D per budget; pooled curve; cap-hit; measured mean peak.
usage: python3 code/ana_p50.py /SSD/actquant_rloop/E-0132/acc12 > p50/ana.md"""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
d = sys.argv[1]; MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('p12/accjobs.txt') if l.strip()}
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split(); fx = int(a[3]) + EX; s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
BUD = ['6', '7', '9.09', '12', '15']
TAGS = {(a, b): (f'P50{a}{b}' if b != '9.09' else dict(G='P46G82', D='P39D6', DG='P39DG6')[a]) for a in ('G', 'D', 'DG') for b in BUD}
se = lambda x: x.std(ddof=1) / len(x) ** .5
R = {}
for k, tag in TAGS.items():
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f): continue
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l)
        if r['k'] in (6, 7, 8, 9): by[(r['id'], r['k'])] = (r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], bool(r['hit_cap']))
    if len(by) == 480: R[k] = by
    else: print(f'<!-- {k} {tag}: {len(by)} rows, skipped -->')
items = lambda: sorted({i for i, _ in next(iter(R.values()))})
def itemacc(k): return np.array([np.mean([R[k][(i, s)][0] for s in (6, 7, 8, 9)]) for i in items()]) * 100
print('## 정확도 (MATH p12 120문항, seed 6-9, 480행/arm)\n\n| 상태 예산 MB | tag G / D / DG | 실제 상태 MB | G % | D % | DG % | cap-hit % G / D / DG | 측정 평균 peak MB G / D / DG |\n|---|---|---|---|---|---|---|---|')
for b in BUD:
    ks = [(a, b) for a in ('G', 'D', 'DG')]
    if not all(k in R for k in ks): print(f'| {b} | 미완 | | | | | | |'); continue
    sb = [int(jobs[TAGS[k]][2].split()[3]) / 1e6 for k in ks]
    v = {k: np.array(list(R[k].values()), float) for k in ks}
    print(f'| {b} | {" / ".join(TAGS[k] for k in ks)} | {sb[0]:.3f} / {sb[1]:.3f} / {sb[2]:.3f} | ' + ' | '.join(f'{v[k][:, 0].mean() * 100:.1f}' for k in ks) + ' | ' + ' / '.join(f'{v[k][:, 3].mean() * 100:.1f}' for k in ks) + ' | ' + ' / '.join(f'{v[k][:, 1].mean():.1f}' for k in ks) + ' |')
print('\n## 쌍 비교 (문항 군집 paired SE, pt)\n\n| 예산 MB | DG-G | D-G | DG-D |\n|---|---|---|---|')
PO = {n: [] for n in ('DG-G', 'D-G', 'DG-D')}
for b in BUD:
    if not all((a, b) in R for a in ('G', 'D', 'DG')): continue
    A = {a: itemacc((a, b)) for a in ('G', 'D', 'DG')}; row = []
    for n, (x, y) in {'DG-G': ('DG', 'G'), 'D-G': ('D', 'G'), 'DG-D': ('DG', 'D')}.items():
        z = A[x] - A[y]; PO[n].append(z); row.append(f'{z.mean():+.1f} ± {se(z):.1f}')
    print(f'| {b} | ' + ' | '.join(row) + ' |')
print('\n각 비교의 differs / same: DG-G differs 할당 규칙(GGA+PW 규칙 → 96그룹 gradient DP, 메뉴 {2..32}, 강제 pivot 없음), same Eq.8 비용 · 코덱 · K3 KV · 상태 바이트(±0.2 %). D-G differs 규칙(→ head별 정확 DP), same 위와 같음. DG-D differs 그룹 풀링(8 head당 폭 1개), same 비용 · 메뉴 · 예산.')
print('\n## 합산 곡선 (예산 평균 paired, 문항 군집 SE)\n')
for n, L in PO.items():
    if len(L) >= 2: z = np.mean(L, 0); print(f'- {n}: {len(L)}개 예산 평균 {z.mean():+.2f} ± {se(z):.2f} pt (예산별: ' + ', '.join(f'{x.mean():+.1f}' for x in L) + ')')
