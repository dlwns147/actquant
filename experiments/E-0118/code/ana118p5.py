"""E-0118 p5 analysis = COPY of ana118p3 with arms S15 / S25 / S40 / S50 added (ALL32 / ALL32f / ALL16 dropped from the arm set), contrasts of every arm vs PK and vs the best arm of the cap
(best = highest overall mean accuracy among the arms with full cells at that cap; key "A-B@M" with B = best), best per (cap, bin) as before.
E-0118 p3 analysis = COPY of ana118p2 with arms ALL32 / ALL32f (row-0 fix) / ALL16 added and paired contrasts ALL16 - S30, ALL16 - S20 (same form as vs PK:
keys arm_only / PK_only = first-arm-only / second-arm-only).
E-0118 p2 analysis (no verdict): cells (arm, M) over pilot118 x seeds, arms PK / SPK (S-9) / S20 / S30 (row arm label before '_').
Per cell: accuracy overall and per A0-length bin, mean n_gen, cap hits, rows with eviction, ledger (max peak, rows over M, infeasible rows),
preempted rows. Per cap: paired contrast of each arm vs PK (d_i = 3-seed mean arm - PK; mean, SD over items, SE = SD / sqrt n, per bin) and
discordant (item, seed) pairs both ways. Best arm per (cap, bin): the arm with the highest mean accuracy, its margin over the runner-up and the
paired SE of that margin over the bin's items (n = 30). tok/s per job from the timing files.
usage: python ana118p2.py <per_unit.jsonl>[,<per_unit.jsonl>...] <pilot118.json> '<timing glob>[,<glob>...]' <out.json>"""
import collections, glob, json, math, sys
U = [json.loads(l) for f in sys.argv[1].split(',') for l in open(f)]
P = {x['id']: x for x in json.load(open(sys.argv[2]))}
U = [u for u in U if u['id'] in P]
arm = lambda u: u['arm'].split('_')[0]
ARMS = [a for a in ('PK', 'SPK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50') if any(arm(u) == a for u in U)]
BINS = ('2-4K', '4-8K', '8-12K', '12-16K')
caps = sorted({u['M'] for u in U}); KS = sorted({u['k'] for u in U}); items = sorted(P); n = len(items)
V = collections.defaultdict(dict)
for u in U:
    key = (u['id'], u['k']); assert key not in V[(arm(u), u['M'])], ('duplicate row', arm(u), u['M'], key)
    V[(arm(u), u['M'])][key] = u['value']
def mean(x): return sum(x) / len(x)
def var(x): m = mean(x); return sum((a - m) ** 2 for a in x) / (len(x) - 1)
def im(a, M, i): return mean([V[(a, M)][(i, k)] for k in KS])
out = dict(n_items=n, seeds=KS, caps=caps, arms=ARMS, rows=len(U), cells={}, contrasts={}, best={})
for M in caps:
    for a in ARMS:
        c = V[(a, M)]
        if not c: continue
        miss = sum((i, k) not in c for i in items for k in KS)
        ra = [u for u in U if u['M'] == M and arm(u) == a]
        out['cells'][f'{a}@{M}'] = dict(
            rows=len(ra), missing=miss, acc=mean([c.get((i, k), 0.0) for i in items for k in KS]) if not miss else None,
            acc_by_bin={b: mean([c[(i, k)] for i in items if P[i]['bin'] == b for k in KS]) for b in BINS} if not miss else None,
            mean_n_gen=mean([u['n_gen'] for u in ra]), hit_cap=sum(u['hit_cap'] for u in ra),
            evicted_rows=sum((u['evict_rounds'] or 0) > 0 for u in ra), infeasible=sum(u['feasible'] is False for u in ra),
            over_M=sum(u['ok'] is False for u in ra), max_ledger_peak=max(u['ledger_peak'] for u in ra), preempted_rows=sum(u['preempted'] > 0 for u in ra))
    full = [a for a in ARMS if V[(a, M)] and out['cells'][f'{a}@{M}']['missing'] == 0]
    if 'PK' in full:
        for a in full:
            if a == 'PK': continue
            di = [im(a, M, i) - im('PK', M, i) for i in items]
            pr = [(V[(a, M)][(i, k)], V[('PK', M)][(i, k)]) for i in items for k in KS]
            out['contrasts'][f'{a}-PK@{M}'] = dict(mean=mean(di), sd_items=math.sqrt(var(di)), se=math.sqrt(var(di) / n),
                                                   by_bin={b: mean([x for x, i in zip(di, items) if P[i]['bin'] == b]) for b in BINS},
                                                   se_by_bin={b: math.sqrt(var([x for x, i in zip(di, items) if P[i]['bin'] == b]) / sum(P[i]['bin'] == b for i in items)) for b in BINS},
                                                   arm_only=sum(x > y for x, y in pr), PK_only=sum(y > x for x, y in pr), pairs=len(pr))
    if len(full) >= 2:
        accs = {a: mean([im(a, M, i) for i in items]) for a in full}; bb = max(full, key=lambda a: accs[a])
        for a in full:
            if a == bb or (a == 'PK' and bb == 'PK'): continue
            di = [im(a, M, i) - im(bb, M, i) for i in items]
            pr = [(V[(a, M)][(i, k)], V[(bb, M)][(i, k)]) for i in items for k in KS]
            out['contrasts'][f'{a}-{bb}@{M}'] = dict(mean=mean(di), sd_items=math.sqrt(var(di)), se=math.sqrt(var(di) / n),
                                                    by_bin={b: mean([x for x, i in zip(di, items) if P[i]['bin'] == b]) for b in BINS},
                                                    se_by_bin={b: math.sqrt(var([x for x, i in zip(di, items) if P[i]['bin'] == b]) / sum(P[i]['bin'] == b for i in items)) for b in BINS},
                                                    arm_only=sum(x > y for x, y in pr), PK_only=sum(y > x for x, y in pr), pairs=len(pr), vs='best')
    for b in BINS:
        ib = [i for i in items if P[i]['bin'] == b]
        if len(full) < 2: continue
        acc = {a: mean([im(a, M, i) for i in ib]) for a in full}
        r = sorted(full, key=lambda a: -acc[a]); d = [im(r[0], M, i) - im(r[1], M, i) for i in ib]
        out['best'][f'{M}|{b}'] = dict(best=r[0], acc=acc[r[0]], runner_up=r[1], margin=mean(d), se=math.sqrt(var(d) / len(ib)), acc_all=acc,
                                       ties=[a for a in full if acc[a] == acc[r[0]]])
    if len(full) >= 2:
        acc = {a: mean([im(a, M, i) for i in items]) for a in full}; r = sorted(full, key=lambda a: -acc[a]); d = [im(r[0], M, i) - im(r[1], M, i) for i in items]
        out['best'][f'{M}|all'] = dict(best=r[0], acc=acc[r[0]], runner_up=r[1], margin=mean(d), se=math.sqrt(var(d) / n), acc_all=acc)
T = []
for gp in sys.argv[3].split(','):
    for f in sorted(glob.glob(gp)):
        for l in open(f):
            t = json.loads(l); T.append(dict(file=f.rsplit('/', 1)[-1], arm=t['arm'], tag=t['tag'], sec=round(t['sec']), gen_tokens=t['gen_tokens'], tok_s=round(t['gen_tokens'] / t['sec']),
                                             n=t['n'], gpu=t['gpu'], over_rows=(t.get('e118') or {}).get('over_rows'), preempt=t['stats'].get('preempt', 0)))
out['timing'] = T
tps = collections.defaultdict(list)
for t in T: tps[t['arm']].append(t['tok_s'])
out['tok_s_by_arm'] = {a: dict(min=min(v), max=max(v), mean=round(mean(v)), jobs=len(v)) for a, v in tps.items()}
json.dump(out, open(sys.argv[4], 'w'), indent=1)
for k, c in out['cells'].items(): print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in c.items() if x != 'acc_by_bin'}, {b: round(v, 3) for b, v in (c['acc_by_bin'] or {}).items()})
for k, c in out['contrasts'].items(): print(k, round(100 * c['mean'], 1), 'se', round(100 * c['se'], 2), 'sd', round(100 * c['sd_items'], 1), 'disc', c['arm_only'], c['PK_only'], {b: round(100 * v, 1) for b, v in c['by_bin'].items()})
for k, c in out['best'].items(): print(k, c['best'], round(100 * c['acc'], 1), 'vs', c['runner_up'], 'margin', round(100 * c['margin'], 1), 'se', round(100 * c['se'], 1))
print(out['tok_s_by_arm'])
