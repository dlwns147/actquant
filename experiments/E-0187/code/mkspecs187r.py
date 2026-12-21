"""E-0187 step 3 recorder specs (login node or CPU, json only; no tokenizer: prompt ids / histories / seeds come from existing records).
Every history gets two rows, as stage 1: EX (stopq@all at t_b: exact state from the deployed boundary) and R0 (deployed HX1017+quad, hook187
kind R with ex = EX: per-head R0 stats). t_b = 1024, window W = 256 writes (n_end = t_b + W + 1), forced along the history.
Sets (disjoint by construction; asserted):
  val : the 55 stage-1 scoring histories (T40 + S15), rows copied from specs/hx_*.json (same rid, seed, history, window): record R0 AND EX
        (the validation gate: table at own width vs the stage-1 per-head R0 / Q9 errors; parity: replay vs the engine); review v4 (4): the
        stage-1 Q9 row too for the first 2 + last 2 histories of each val job (16 histories: 10 T + 6 S): own-input Q9 parity
  cal / ho : NEW histories, never scored in stage 1, split alternately (item order) into calibration (law fitting) and held-out (frozen
        forecasts). Pools: T-like = E-0185 Phase A QQ rows (deployed HX1017+quad free MATH generations, E-0185 out/x2a_*) and S-like = E-0185 x4h
        HXR0 rows (deployed, struct) that are NOT among the 55, hold >= t_b + W + 1 tokens and NO </think> (id 248069) in the first t_b + W + 1
        (the same thinking window as T / S); first N_T T-like and N_S S-like in item order (pi), alternating cal / ho. Record R0 only.
Also writes results/heads187r.json: the frozen 96-head snapshot sample (stratified by HX1017 width x layer band of 6, seed 187, equal per cell
as far as the cell holds heads; snapshots serve the replay-vs-engine parity check only).
usage: mkspecs187r.py OUTDIR [--n-t 32 --n-s 16 --per-job 16]  (OUTDIR = the cluster specs dir; heads file -> ../results/heads187r.json)"""
import json, os, glob, hashlib, argparse, random
import numpy as np
A = '/data-store1/leesangjun/SSD/SJ/actquant_rloop'
E185 = f'{A}/E-0185/out'; E187S = f'{A}/E-0187/specs'
BITS = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/results/bytes187_bits.npz'
ALL = ','.join(map(str, range(24))); TE_ID = 248069; TB = 1024; W = 256


def val_rows():
    out = {}
    for f in sorted(glob.glob(f'{E187S}/hx_[0-9][0-9].json')):
        for r in json.load(open(f))['rows']:
            if r['meta']['arm'] in ('EX', 'R0', 'Q9'):
                r = dict(r); r.pop('save_lp', None); r['meta'] = dict(r['meta'], set='val')
                out.setdefault((r['meta']['window'], r['meta']['hid']), []).append(r)
    assert len(out) == 55 and all(sorted(x['meta']['arm'] for x in v) == ['EX', 'Q9', 'R0'] for v in out.values()), len(out)
    return out


def new_rows(hid, win, x, sett):
    g = f'{hid}{win}'; meta = dict(hid=hid, window=win, task=x['meta']['task'], item=x['meta']['item'], W=W, set=sett, src=x['rid'])
    base = dict(group=g, prompt_ids=x['prompt_ids'], hist=x['gen'], kind='Q', t_b=TB, sched=[], after='forced', seed=x['seed'], n_end=TB + W + 1)
    ex = dict(base, rid=f'{g}_EX', actions=[f'stopq@{ALL}'], klref=None, meta=dict(meta, arm='EX'))
    r0 = dict(base, rid=f'{g}_R0', actions=[], klref=f'{g}_EX', meta=dict(meta, arm='R0'), arm187=dict(kind='R', p=1, t0=TB, ex=f'{g}_EX'))
    return [ex, r0]


def pool(pat, arm, used):
    P = []
    for f in sorted(glob.glob(f'{E185}/{pat}')):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if r['meta'].get('arm') != arm or r['meta']['hid'] in used: continue
            g = r['gen']
            if len(g) < TB + W + 1 or TE_ID in g[:TB + W + 1]: continue
            P.append(r)
    P.sort(key=lambda r: r['meta']['pi']); return P


def heads96():
    b = np.load(BITS)['HX'].reshape(24, 32); rng = random.Random(187); cells = {}
    for j in range(24):
        for h in range(32): cells.setdefault((int(b[j, h]), j // 6), []).append((j, h))
    keys = sorted(cells); quota = {k: 0 for k in keys}; left = 96
    while left:                                          # equal per cell as far as each cell holds heads
        open_ = [k for k in keys if quota[k] < len(cells[k])]
        for k in open_:
            if left == 0: break
            quota[k] += 1; left -= 1
    sel = []
    for k in keys: sel += sorted(rng.sample(cells[k], quota[k]))
    return sorted(sel), {f'w{k[0]}_band{k[1]}': quota[k] for k in keys}


def main():
    p = argparse.ArgumentParser(); p.add_argument('outdir'); p.add_argument('--n-t', type=int, default=32); p.add_argument('--n-s', type=int, default=16)
    p.add_argument('--per-job', type=int, default=16); a = p.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    V = val_rows(); used = {h for _, h in V}
    PT = pool('x2a_0[0-9].jsonl', 'QQ', used); PS = pool('x4h_0[0-9].jsonl', 'HXR0', used)
    assert len(PT) >= a.n_t and len(PS) >= a.n_s, ('pool too small', len(PT), len(PS))
    sets = dict(cal=[], ho=[])
    for win, P, n in (('T', PT, a.n_t), ('S', PS, a.n_s)):
        for i, x in enumerate(P[:n]):
            s = 'cal' if i % 2 == 0 else 'ho'; sets[s].append(new_rows(x['meta']['hid'], win, x, s))
    hids = {s: {r[0]['meta']['hid'] for r in v} for s, v in sets.items()}
    assert not (hids['cal'] & hids['ho']) and not (hids['cal'] & used) and not (hids['ho'] & used)
    man = dict(t_b=TB, W=W, pools=dict(T_like=len(PT), S_like=len(PS)), jobs=[])
    groups = dict(val=[V[k] for k in sorted(V, key=lambda z: (z[0] != 'T', z[1]))], cal=sets['cal'], ho=sets['ho'])
    for s, hs in groups.items():
        for i in range(0, len(hs), a.per_job):
            nm = f'rec_{s}_{i // a.per_job:02d}'; blk = hs[i:i + a.per_job]
            qsel = set(range(min(2, len(blk)))) | set(range(max(0, len(blk) - 2), len(blk))) if s == 'val' else set()   # Q9 parity: first 2 + last 2
            rows = [r for k, h in enumerate(blk) for r in h if r['meta']['arm'] != 'Q9' or k in qsel]
            fn = f'{a.outdir}/{nm}.json'; json.dump(dict(rows=rows, seed=187, plan='HX1017'), open(fn, 'w'))
            man['jobs'].append(dict(job=nm, set=s, rows=len(rows), q9par=[blk[k][0]['meta']['hid'] + blk[k][0]['meta']['window'] for k in sorted(qsel)], hids=[h[0]['meta']['hid'] + h[0]['meta']['window'] for h in hs[i:i + a.per_job]],
                                    sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    man['sets'] = {s: sorted(h[0]['meta']['hid'] + h[0]['meta']['window'] for h in hs) for s, hs in groups.items()}
    man['q9par'] = sorted(g for j in man['jobs'] for g in j['q9par'])
    json.dump(man, open(f'{a.outdir}/rec_manifest.json', 'w'), indent=1)
    sel, quota = heads96(); hf = os.path.join(os.path.dirname(os.path.abspath(a.outdir)), 'results', 'heads187r.json')
    os.makedirs(os.path.dirname(hf), exist_ok=True); json.dump(sel, open(hf, 'w'))
    print(json.dumps(dict(jobs=[(j['job'], j['rows']) for j in man['jobs']], pools=man['pools'], n={s: len(v) for s, v in man['sets'].items()}, heads96=quota)))


if __name__ == '__main__': main()
