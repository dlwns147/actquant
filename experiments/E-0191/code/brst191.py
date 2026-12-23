"""brst191.py: br190.py + two row actions for step 15 (state x rule), as sched actions of all layers:
  dump        store this row's state (deployed row: decoded matrix + queue; exact row: f32) under its meta 'key'; all dump rows of a spec fire at the same token; file E191_DUMP
  load:NAME   f32 slab := the state saved in E191_ST/NAME.pt under the row's meta 'key', queue emptied, mode 0; 'encode' after it (same list) writes it once with THIS engine's plan as a deployed write (quad phase of the row, RSR pass; from E-0190 brr190.write_fresh), mode 1.
              'reencode' = the old path (ls126._write with the phase left over from the prefill): WRONG for 2-bit heads under quad (partner p12), kept only to show the error in the smoke
Prints, at every load + reencode, |decoded - loaded|^2 / |loaded|^2 (median, largest over heads). usage and env as br190.py"""
import os, sys, json
import br190 as BN, torch, ls126, d170
B = BN.BR.B; a0 = B.apply_actions; arg = lambda n: sys.argv[sys.argv.index(n) + 1]; ROWS = json.load(open(arg('--spec')))['rows']; KEY = [x['meta'].get('key') for x in ROWS]; F = {}
def write_fresh(ss, stA, rows):
    import statecodecs as C
    MF = BN.BR.EF.MF; T = {r: int(d170.TT[r]) - 1 for r in rows}; tt = d170.TT.clone() - 1; keep = dict(d170.CUR); mx = 0.
    try:
        for j, d in stA.items():
            md = torch.ones_like(d['mode']); e0 = {}
            for r in rows:
                md[r] = 2; d170.CUR.update(layer=j, t=T[r], seed=int(d170.SB[r])); ls126._write(ss, {'S': {j: d}}, [torch.tensor([r], dtype=torch.long, device=ss.dev)])
                x = d['f32'][r:r + 1]; bits, w = ls126._plan(ss, j); ref = C.fit_codes(x, bits, w, ss.base.group, None)[0][0].float(); got = B.eff_state(ss, d, j, [r])[0]
                m = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)); assert m < 1e-5, ('stored code does not decode to the fit', j, r, m); mx = max(mx, m); e0[r] = float((ref - x[0]).double().square().sum())
            cnt = torch.zeros(MF, ss.lay[j].H, 3, device=ss.dev); BN.G9.step(ss.lay[j], d, d['f32'], md, tt, BN.S.ut[j], cnt, BN.LAM, j, d170.DM)
            for r in rows: a = float(cnt[r, :, 1].double().sum()); assert abs(a - e0[r]) <= 1e-2 * e0[r], ('RSR pass read another rounding', j, r, a, e0[r]); d['mode'][r] = 1
    finally: d170.CUR.clear(); d170.CUR.update(keep)
    print(f'[brst191] encoded {len(rows)} rows, phases {min(T.values())}-{max(T.values())} ({len(set(T.values()))} different), decode against fit {mx:.1e}', flush=True)
def aa(eng, sl, todo, rid2row):
    ss = eng.state_store; stA = sl.state['S']; dm = [r for r, ac in todo if 'dump' in ac]; ld = [(r, a.split(':')[1]) for r, ac in todo for a in ac if a.startswith('load:')]
    if dm:
        P = os.environ['E191_DUMP']; assert not os.path.exists(P), 'second dump step'; X = {}
        for i, (j, d) in enumerate(stA.items()): X[i] = torch.cat([torch.stack([BN.BR.src_state(ss, d, j, r) for r in dm[z:z + 16]]).cpu() for z in range(0, len(dm), 16)])
        torch.save(dict(key=[KEY[r] for r in dm], X=X), P); print(f'[brst191] saved {len(dm)} rows, state norm {float(sum(x.pow(2).sum() for x in X.values())) ** .5:.4g}', flush=True)
    for r, n in ld:
        if n not in F: z = torch.load(f"{os.environ['E191_ST']}/{n}.pt", mmap=True, weights_only=True); F[n] = {k: i for i, k in enumerate(z['key'])}, z['X']
        ix, X = F[n]
        for i, (j, d) in enumerate(stA.items()):
            d['f32'][r].copy_(X[i][ix[KEY[r]]].to(eng.dev)); d['mode'][r] = 0
            for q in B.QN: d[q][r].zero_()
    fr = [r for r, ac in todo if 'encode' in ac]; rest = [(r, [a for a in ac if a not in ('dump', 'encode') and not a.startswith('load:')]) for r, ac in todo]; rest = [(r, a) for r, a in rest if a]
    if rest: a0(eng, sl, rest, rid2row)
    if fr: write_fresh(ss, stA, fr)
    old = [r for r, a in rest if 'reencode' in a]
    for nm, RR in (('encode', fr), ('reencode (old)', old)):
        en = [(r, n) for r, n in ld if r in set(RR)]; E = {}
        if not en: continue
        for i, (j, d) in enumerate(stA.items()):
            for z in range(0, len(en), 16):
                b = en[z:z + 16]; x = torch.stack([F[n][1][i][F[n][0][KEY[r]]] for r, n in b]).to(eng.dev); y = B.eff_state(ss, d, j, [r for r, _ in b]); e = ((x - y).pow(2).sum((-1, -2)) / x.pow(2).sum((-1, -2)).clamp_min(1e-30)).cpu()
                for h, bt in enumerate(ss.lay[j].bits):
                    for q, (_, n) in enumerate(b): E.setdefault((n, int(bt)), []).append(float(e[q, h]))
        print(f'[brst191] {nm}: relative squared error, median / 99 % by (state, bits):', {f'{k[0]} {k[1]}b': (round(float(torch.tensor(v).median()), 5), round(float(torch.tensor(v).quantile(.99)), 4)) for k, v in sorted(E.items()) for v in [v[:10 ** 6]]}, flush=True)
    if ld and not fr and not old: print(f'[brst191] loaded {len(ld)}, not encoded', flush=True)
    torch.cuda.synchronize()
B.apply_actions = aa
if __name__ == '__main__': BN.main()
