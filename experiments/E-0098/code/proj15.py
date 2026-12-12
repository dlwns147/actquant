"""E-0098 exec_15 wall-time projection for the E-0100 600-item set (short200 + e90 + new200) at output cap C (default 16,384).
usage: proj15.py lens <out.json> <file.jsonl> ...        per file: n_tokens, prompt_len (arm / set from the file name <ARM>_<SET>[a|b].jsonl)
       proj15.py sim <lens.json[,..]> <prof_dir> <out.json> [C=16384] [B=256]
       proj15.py val <prof_dir> <out.json> <rows.jsonl>:<timing.jsonl>:<j|k>:<arm> ...   (simulator vs a measured run)
sim: a replay of engine98i.EngineI.run's scheduler (slices of MF = 128 rows, B / MF slices stepped in turn, a free row is refilled
from the queue at once, in-slice compaction to the smallest tier >= live rows and cross-slice compaction once the queue is empty) with
  - per-item decode lengths = the arm's own recorded n_tokens (engine98g / engine98j E-0100 rows) capped at C; a set with fewer than
    200 recorded rows is bootstrapped to 200 (seed 0; counted in 'resampled');
  - step time t(m, L) = the prof15 median step + host ms at tier m, linear in the mean live context L between the L0 = 1,024 and
    16,384 measurements (flat below 1,024, extrapolated above 16,384);
  - prefill 0.15 s per 1,024 prompt tokens per admitted item (exec_13).
Two schedules per arm and engine: 'per-set' (three jobs of 200 items, GPU time summed) and 'pool' (one job of the 600 items in set order,
run100k --items a,b,c). Reports GPU-hours and tok/s; the KV-only arms (R, K, K2) use the k (= engine98j code) tables for both engines."""
import json, math, os, random, re, sys


def lens(out, files):
    res = {}
    for f in files:
        m = re.match(r'([A-Za-z0-9]+)_(short200|e90|new200)[ab]?\.jsonl$', os.path.basename(f))
        if not m: continue
        arm, st = m.groups(); d = res.setdefault(arm, {}).setdefault(st, {})
        for l in open(f):
            try: x = json.loads(l)
            except Exception: continue
            d[str(x['id'])] = [int(x['n_tokens']), int(x.get('prompt_len', 200)), int(x.get('cap', 0))]
    json.dump(res, open(out, 'w'))
    print(json.dumps({a: {s: len(v) for s, v in d.items()} for a, d in res.items()}))


def tier_of(n, MF, TMIN=8):
    t = MF
    for x in [MF] + [y for y in (256, 128, 64, 32, 16, 8) if y < MF and y >= TMIN]:
        if x >= n: t = x
    return t


def table(prof_dir, eng, arm, MF=128):
    T = {}
    for L0 in (1024, 16384):
        f = f'{prof_dir}/prof_{eng}_{arm}_MF{MF}_L{L0}.json'
        if not os.path.exists(f): return None
        d = json.load(open(f))
        T[L0] = {int(v['m']): v['step_ms'] + (v['host_ms'] or 0) for v in d['tiers'].values()}
    return T


def tstep(T, m, L):
    a, b = T[1024].get(m), T[16384].get(m)
    f = (max(L, 1024) - 1024) / (16384 - 1024)
    return (a + (b - a) * f) / 1e3


def sim(items, T, B=256, MF=128):
    """items: list of (decode steps, prompt_len). Returns wall seconds (one GPU)."""
    nsl = (B + MF - 1) // MF; q = list(items); wall = 0.0
    S = [[None] * MF for _ in range(nsl)]
    def admit(s, r):
        n, pl = q.pop(0); nonlocal_wall[0] += 0.15 * pl / 1024; S[s][r] = [n, pl]
    nonlocal_wall = [0.0]
    for s in range(nsl):
        for r in range(min(MF, B - s * MF)):
            if q: admit(s, r)
    while any(x is not None for sl in S for x in sl):
        for s in range(nsl):
            live = [r for r in range(MF) if S[s][r] is not None]
            if not live: continue
            if not q:
                m = tier_of(len(live), MF); hi = [r for r in live if r >= m]; free = [r for r in range(m) if S[s][r] is None]
                for r, r2 in zip(hi, free): S[s][r2], S[s][r] = S[s][r], None
                live = [r for r in range(MF) if S[s][r] is not None]
            m = tier_of(max(live) + 1, MF)
            L = sum(S[s][r][1] for r in live) / len(live)
            nonlocal_wall[0] += tstep(T, m, L)
            for r in live:
                S[s][r][0] -= 1; S[s][r][1] += 1
                if S[s][r][0] <= 0:
                    S[s][r] = None
                    if q: admit(s, r)
        if not q and nsl > 1:
            for kb in range(nsl - 1, 0, -1):
                rows = [r for r in range(MF) if S[kb][r] is not None]
                if not rows: continue
                free = [(s, r) for s in range(kb) for r in range(MF) if S[s][r] is None]
                if len(free) < len(rows): break
                for r, (s2, r2) in zip(rows, free): S[s2][r2], S[kb][r] = S[kb][r], None
    return nonlocal_wall[0]


def main_sim(lens_files, prof_dir, out, C=16384, B=256):
    L = {}
    for f in lens_files.split(','):
        for a, d in json.load(open(f)).items():
            for s, v in d.items(): L.setdefault(a, {}).setdefault(s, {}).update(v)
    rng = random.Random(0); res = {}
    for arm in ('R', 'K', 'K2', 'S5', 'K2S5', 'Sb', 'S'):
        if arm not in L: continue
        sets = {}; resampled = {}
        for st in ('short200', 'e90', 'new200'):
            v = list(L[arm].get(st, {}).values())
            if not v: continue
            xs = [(min(n, C), pl) for n, pl, _ in v]
            if len(xs) < 200:
                resampled[st] = len(xs); xs = xs + [rng.choice(xs) for _ in range(200 - len(xs))]
            sets[st] = xs
        if len(sets) < 3: res[arm] = dict(missing_sets=[s for s in ('short200', 'e90', 'new200') if s not in sets]); continue
        ntok = sum(n for xs in sets.values() for n, _ in xs)
        r = dict(tokens=ntok, resampled=resampled, mean_len=ntok / 600, frac_at_cap=sum(1 for xs in sets.values() for n, _ in xs if n >= C) / 600)
        for eng in ('j', 'k'):
            T = table(prof_dir, eng if arm not in ('R', 'K', 'K2') else 'k', arm)
            if T is None: r[eng] = None; continue
            per = sum(sim(xs, T, B) for xs in sets.values()); pool = sim([x for st in ('short200', 'e90', 'new200') for x in sets[st]], T, B)
            r[eng] = dict(per_set_h=per / 3600, pool_h=pool / 3600, per_set_tok_s=ntok / per, pool_tok_s=ntok / pool,
                          step128_L1k_ms=T[1024].get(128), step8_L1k_ms=T[1024].get(8))
        if r.get('j') and r.get('k'): r['speedup_pool_k_vs_perset_j'] = r['j']['per_set_h'] / r['k']['pool_h']
        res[arm] = r; print(arm, json.dumps(r), flush=True)
    json.dump(dict(C=C, B=B, MF=128, prof_dir=prof_dir, arms=res), open(out, 'w'), indent=1)


def validate(prof_dir, out, runs):
    """runs: <rows.jsonl>:<timing.jsonl>:<eng>:<arm> ...: simulate the run's own items (n_tokens, prompt_len) at its B and compare
    with its measured wall (timing 'sec', which also holds prefill, sampler and host time)."""
    res = []
    for r in runs:
        rows, tim, eng, arm = r.split(':')
        items = [(json.loads(l)['n_tokens'], json.loads(l)['prompt_len']) for l in open(rows)]
        t = json.loads(open(tim).readlines()[-1]); T = table(prof_dir, eng, arm)
        sim_s = sim(items, T, B=int(t['B'])) if T else None
        res.append(dict(run=os.path.basename(rows), eng=eng, arm=arm, n=len(items), B=t['B'], measured_s=t['sec'], sim_s=sim_s, ratio=(sim_s / t['sec']) if sim_s else None))
        print(json.dumps(res[-1]), flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'lens': lens(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == 'val': validate(sys.argv[2], sys.argv[3], sys.argv[4:])
    else: main_sim(sys.argv[2], sys.argv[3], sys.argv[4], *(int(x) for x in sys.argv[5:]))
