"""E-0187 spec builder (login node, no tokenizer: prompt ids / histories / seeds come from the E-0185 Exp 1 forced specs).
Histories: T = the 40 capped HX1017 MATH histories (x1Tfh_*), S = the 15 capped HX1017 JSON histories (x1Sfp_*), t_b = 1024, window
W_h = E-0185's (256 for all but a few), n_end = t_b + W + 1, forced along the history.
Rows per history (klref = EX for all but EX):
  HX-plan jobs (plan HX1017):  EX (stopq@all at t_b = exact state from the deployed state at t_b), R0 (deployed, stats), Z1 (D p=1 force:
                               reenc every write, codec-path control), D4 (D p=4, PW kept, unfunded: memory exceeds budget, diagnostic),
                               Q9 (stopq@all at t_b, boundary state encoded once (review v2), + Q p=9: queue re-purposed, 6,997,856 B), Q1 (same init, p=1)
  funded jobs (plan D4F):      EX (within-width diagnostic ref), R0F, D4F (D p=4 from the first decode write, funded: 6,997,856 B); R0F and D4F
                               also scored against the HX jobs' EX distribution (klext; review v2 (2))
usage: mkspecs187.py main OUTDIR [--per-job N]  |  mkspecs187.py smoke OUTDIR"""
import json, sys, os, glob, hashlib, argparse
E185 = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0185/specs'
ALL = ','.join(map(str, range(24)))


def histories():
    H = {}
    for f in sorted(glob.glob(f'{E185}/x1Tfh_c*.json')) + sorted(glob.glob(f'{E185}/x1Sfp_*.json')):
        for r in json.load(open(f))['rows']:
            if r['meta']['arm'] == 'EX':
                hid = r['meta']['hid']; win = r['meta']['window']
                H[(win, hid)] = dict(hid=hid, win=win, prompt_ids=r['prompt_ids'], hist=r['hist'], seed=r['seed'], t_b=r['t_b'], W=r['meta']['W'],
                                     task=r['meta']['task'], item=r['meta']['item'])
    return H


def rows_for(h, arms, n_end=None, lpfile=None):
    g = f"{h['hid']}{h['win']}"; out = []; ne = n_end or h['t_b'] + h['W'] + 1
    for an, acts, arm in arms:
        r = dict(rid=f'{g}_{an}', group=g, prompt_ids=h['prompt_ids'], hist=h['hist'], kind='Q', t_b=h['t_b'], actions=acts, sched=[], after='forced',
                 seed=h['seed'], n_end=ne, klref=None if an == 'EX' else f'{g}_EX', meta=dict(hid=h['hid'], window=h['win'], task=h['task'], item=h['item'], arm=an, W=h['W']))
        if arm is not None:
            r['arm187'] = dict(arm, t0=h['t_b'], ex=None if arm.get('noex') else f'{g}_EX')
            if arm.get('from_start'): r['arm187'].update(t0=1, s0=h['t_b'])      # D4F: deferral from the first decode write (deployed config), stats from t_b
        if an == 'EX' and lpfile is None: r['save_lp'] = 1                         # HX jobs: the common reference distribution for the funded jobs
        if lpfile is not None: r['klext'] = lpfile                                 # EX_F too: distance of the D4F boundary from the HX reference
        out.append(r)
    return out


SQ = [f'stopq@{ALL}']
ARMS_HX = [('EX', SQ, None), ('R0', [], dict(kind='R', p=1)), ('Z1', [], dict(kind='D', p=1, force=1)), ('D4', [], dict(kind='D', p=4)),
           ('Q9', SQ, dict(kind='Q', p=9)), ('Q1', SQ, dict(kind='Q', p=1))]
ARMS_F = [('EX', SQ, None), ('R0F', [], dict(kind='R', p=1)), ('D4F', [], dict(kind='D', p=4, from_start=1))]


def write(outdir, tag, jobs, plan, extra=None):
    os.makedirs(outdir, exist_ok=True); man = []
    for i, rows in enumerate(jobs):
        nm = f'{tag}_{i:02d}'; fn = f'{outdir}/{nm}.json'
        json.dump(dict(rows=rows, seed=187 + i, plan=plan, **(extra or {})), open(fn, 'w'))
        man.append(dict(job=nm, rows=len(rows), hids=sorted({r['meta']['hid'] for r in rows}), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    json.dump(man, open(f'{outdir}/{tag}_manifest.json', 'w'), indent=1); print(tag, [(m['job'], m['rows']) for m in man])


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('outdir'); p.add_argument('--per-job', type=int, default=8)
    a = p.parse_args(); H = histories(); keys = sorted(H, key=lambda z: (z[0] != 'T', z[1]))
    print('histories', sum(1 for k in keys if k[0] == 'T'), 'T', sum(1 for k in keys if k[0] == 'S'), 'S')
    if a.mode == 'main':
        ch = [keys[i:i + a.per_job] for i in range(0, len(keys), a.per_job)]
        write(a.outdir, 'hx', [[r for k in c for r in rows_for(H[k], ARMS_HX)] for c in ch], 'HX1017')
        lpf = {k: f"/SSD/actquant_rloop/E-0187/out/hx_{i:02d}.jsonl.lp_{H[k]['hid']}{H[k]['win']}_EX.pt" for i, c in enumerate(ch) for k in c}
        cf = [keys[i:i + 2 * a.per_job] for i in range(0, len(keys), 2 * a.per_job)]
        write(a.outdir, 'fd', [[r for k in c for r in rows_for(H[k], ARMS_F, lpfile=lpf[k])] for c in cf], 'D4F')
    elif a.mode == 'smoke':      # 1 history, short window (40 writes: 10 p=4 commits, 5 queue rollovers), gate rows
        h = H[('T', 'c001')]
        arms = ARMS_HX + [('P1', [], dict(kind='D', p=1)), ('D4ref', [], dict(kind='D', p=4, ref=1, noex=1)), ('Dinfref', [], dict(kind='D', p=10 ** 9, ref=1, noex=1)),
                          ('Q9ref', SQ, dict(kind='Q', p=9, ref=1, noex=1))]
        write(a.outdir, 'smoke', [rows_for(h, arms, n_end=h['t_b'] + 41)], 'HX1017', extra=dict(spare=1))
        write(a.outdir, 'smokef', [rows_for(h, ARMS_F, n_end=h['t_b'] + 41, lpfile='/SSD/actquant_rloop/E-0187/out/smoke_00.jsonl.lp_c001T_EX.pt')], 'D4F')


if __name__ == '__main__': main()
