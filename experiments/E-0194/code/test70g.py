"""test70g.py: CPU test of mix70.py's driver part (no model, no GPU): the real mix70 / cmp191 / lin191 / br190 / br184 / ls126 / d170 code on the 2-layer stand-in engine of E-0190/test_br190.py, kernels run by trishim190.
Rows: 0 codec | 1 both layers freed at token 2 | 2 only layer 1 freed | 3 as 1, ends after step 6. E194_S = 1: rows 1-3 against the same rows never freed (cmp191.step_cmp), every byte;
E194_S = 0 E194_SHADOW = 1: output and FP32 state against mix68's step, every byte, + the explicit state; rand: runs, signs, statistics;
E194_SMAP=mixed (0 1 2 0 1 2 .. by head, made here) E194_SHADOW=1: s = 1 heads against the codec that was never left, every byte, s = 0 heads against mix68; both shadows of mix70 must say so too.
usage: E194_S=.. | E194_SMAP=mixed  [E194_SHADOW=1]  test70g.py"""
import os, sys, json, types, tempfile
os.environ['E93_MF'] = '4'; MF = 4; T_ = 12; D = tempfile.mkdtemp(); MIX = os.environ.get('E194_SMAP') == 'mixed'; sys.argv = ['mix70.py', '--spec', D + '/s.json', '--out', D + '/o.jsonl']
import numpy as np, torch
torch.cuda.synchronize = lambda *a: None
if MIX: os.environ['E194_SMAP'] = D + '/map.npz'; np.savez(D + '/map.npz', s=(np.arange(24)[:, None] + np.arange(32)[None]) % 3)
import mix70 as X, test190s1 as T1, trishim190 as TS
NL, H, Hk, K, V = 2, 8, 4, 128, 128; np.savez(D + '/tab.npz', UT=T1.tables('', NL, H).numpy(), kinds=np.array(['RSR-W', 'FLIP']), fit_rids=np.arange(24)); B9, CP, LN, ls126, d170 = X.BN, X.CP, X.LN, X.ls126, X.d170; B9.TAB = D + '/tab.npz'
f0 = TS.fake; TS.fake = lambda: X._more(f0()); ms = TS.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k', 'mix70k')); PER = ms.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); BITS = [[2, 3, 4, 6, 8, 2, 3, 2], [8, 2, 2, 4, 6, 3, 2, 4]]
X.K9 = CP.K9 = ms.cmp191k; X.K7 = ms.mix70k; CP.CO = CP.CO[:, :H]; LN.CO = {k: v[:, :H] for k, v in LN.CO.items()}; LN.ORD.update({0: 0, 1: 1}); X.KEY.append(X.row_keys([f'r{i}' for i in range(MF)], 5))
RSR = {r: [[1, ['rsr']]] for r in range(MF)}; SCH = {0: RSR[0], 1: RSR[1] + [[2, ['stopq@0,1']]], 2: RSR[2] + [[2, ['stopq@1']]], 3: RSR[3] + [[2, ['stopq@0,1']]]}; step_mix = X.step70


class Eng:
    def __init__(s): s.dev = torch.device('cpu'); s.lay = {}; s.state_store = types.SimpleNamespace(lay=s.lay, dev=s.dev); s.n = 0
    def step(s, sl, toks, m=None):
        s.o = []
        for j, d in sl.state['S'].items():
            inp = T1.inputs(MF, H, Hk, s.dev, 100 * s.n + j); o = torch.zeros(MF * H, V, dtype=torch.bfloat16); ls126.step_ls(ms.gdn126s, None, j, *inp, o, s.lay[j], d, s.SS, True, MF, H, Hk, K, V, 8, 4, {}, PER); s.o.append(o.view(MF, -1).clone())
        s.n += 1; return s.o


def go(step, sched, install):
    e = Eng(); S = {}; ls126._C.clear(); CP.BUF.clear(); CP.CS.clear()
    for j in range(NL): e.lay[j], d = T1.make_layer(BITS[j], MF, e.dev, 20 + j); S[j] = dict(d, f32=torch.zeros(MF, H, K, V), mode=torch.ones(MF, dtype=torch.int32))
    e.SS = torch.zeros(MF, H, K, V); d170.TT = torch.arange(MF, dtype=torch.int32) + 40; d170.SB = d170.TT; d170.NLAY[0] = NL; sl = types.SimpleNamespace(state=dict(S=S), items=[dict(_gen=[]) for _ in range(MF)]); B9.S.active, B9.S.done, B9.S.writes = {}, {}, {}
    B9.EI.build = lambda *a, **k: (e, None); install(); B9.G9 = ms.gdn190r; ls126.step_ls = step; B9.EI.build(); log = []
    for n in range(T_):
        for it in sl.items:
            if it: it['_gen'].append(0)
        for f in (1, 2):        # two firings of one token stay apart, as in the driver
            td = [(r, a) for r, sc in sched.items() for t, a in sc if t == n + 1 == f and sl.items[r]]
            if td: B9.apply190(e, sl, td, {}, None)
        o = e.step(sl, None, MF); log.append(dict(o=o, S={(j, k): v.clone() for j, d in S.items() for k, v in d.items()}, F={j: X.SH[j]['f32'].clone() for j in X.SH}))
        if n == 5: sl.items[3] = None
    return log, S


ap0 = B9._apply; ck = T1.check
if MIX:
    ref, _ = go(CP.step_cmp, RSR, X.i0); new, S = go(step_mix, SCH, X.install); fr = {(1, 0), (1, 1), (2, 1), (3, 0), (3, 1)}
    LN.ST.clear(); LN.s0 = CP.step_cmp; B9._apply = ap0; law, _ = go(LN.step_lin, SCH, X.i0); q = dict(code=0, out=0, lawout=0); n1 = n0 = 0
    for n in range(T_):
        for r in range(MF):
            for j in range(NL):
                if r == 3 and n > 5: continue
                L, _ = T1.make_layer(BITS[j], 1, X.CPU, 1)
                for h, (_, co, ao, nb, na) in enumerate(L.heads):
                    k = int(X.SM[j, h]) if (r, j) in fr and n > 0 else 1; ov = lambda l: l[n]['o'][j][r].view(H, V)[h]; g = lambda l, x, a, b_: l[n]['S'][j, x][r, a:b_]
                    if k == 1: n1 += 1; q['code'] += int((g(ref, 'codes', co, co + nb) != g(new, 'codes', co, co + nb)).sum()) + int((g(ref, 'aux', ao, ao + na) != g(new, 'aux', ao, ao + na)).sum()); q['out'] += int((ov(ref) != ov(new)).sum())
                    if k == 0: n0 += 1; q['lawout'] += int((ov(law) != ov(new)).sum())
    ck(not any(q.values()), f'g7 mixed map: {n1} head-writes with s = 1 or not freed == the codec never left, {n0} with s = 0 == output of mix68; values that differ {q}'); t = X.DIFF[1].sum(0).tolist(); ck(t[:4] == [0] * 4 and t[4] > 0 and 0 < float(X.DIFF[0].max()) < 1e-5, f'g8 the two shadows: s = 1 differing values {t[:4]} in {t[4]} head-writes, s = 0 state difference {float(X.DIFF[0].max()):.1e}')
elif X.MODE_S == '1':
    ref, _ = go(CP.step_cmp, RSR, X.i0); new, S = go(step_mix, SCH, X.install); L_ = range(NL)
    bad = lambda ks: {k: sum(int((T1.raw(a['S'][j, k])[r] != T1.raw(b['S'][j, k])[r]).sum()) for n, (a, b) in enumerate(zip(ref, new)) for r in range(MF) for j in L_ if not (r == 3 and n > 5)) for k in ks}
    ob = sum(int((a['o'][j][r] != b['o'][j][r]).sum()) for n, (a, b) in enumerate(zip(ref, new)) for r in range(MF) for j in L_ if not (r == 3 and n > 5)); q = X.FREE[0]; f8 = X.take(dict(ref[-1]['S'][0, k] if 0 else {}, **{k: ref[-1]['S'][0, k] for k in ('qp', 'qps', 'qv', 'qvs')}), 1, None)
    ck(not any(bad(('codes', 'aux')).values()) and ob == 0, f'g1 s = 1, rows freed on all, on one and on no layer == the codec that was never left, {T_} steps: differing bytes {bad(("codes", "aux"))}, outputs {ob}'); ck(torch.equal(q['P'][1], f8[1]) and torch.equal(q['V'][1], f8[2]), 'g2 the FP32 queue at the end == the decoded stored queue')
else:
    new, S = go(step_mix, SCH, X.install)
    if X.SHADOW:
        s1 = [{j: v for j, v in l['F'].items()} for l in new]; LN.ST.clear(); LN.s0 = CP.step_cmp; B9._apply = ap0; ref, _ = go(LN.step_lin, SCH, X.i0); fr = [(1, 0), (1, 1), (2, 1), (3, 0), (3, 1)]; ok = lambda n, r: not (r == 3 and n > 5)
        ck(all(torch.equal(ref[n]['S'][j, 'f32'][r], s1[n][j][r]) for n in range(1, T_) for r, j in fr if ok(n, r)) and all(torch.equal(ref[n]['o'][j][r], new[n]['o'][j][r]) for n in range(T_) for r in range(MF) for j in range(NL) if ok(n, r)), 'g3 s = 0 with the shadow: output and FP32 state == mix68, every step'); ck(float(X.DIFF[0].max()) < 1e-5, f'g4 explicit M + queue against the state of mix68: {float(X.DIFF[0].max()):.1e}')
    st = torch.stack([X.FREE[j]['ST'] for j in range(NL)]); w = st[..., 0].amax(-1); print('     writes by layer x row', w.tolist(), '| sum of s, row 1', st[:, 1, :, 12].tolist()); ck(w.tolist() == [[0, T_ - 1, 0, 5], [0, T_ - 1, T_ - 1, 5]], 'g5 statistics: only freed pairs, only while the row lives')
    n = X.K7.NAMES.index('lag1_pairs'); ck(bool((st[..., n] == (st[..., 0] - 1).clamp_min(0)).all()) and bool(torch.isfinite(st).all()), 'g6 one lag pair less than writes, all finite')
print('ALL PASS' if not T1.fails else f'FAILED {T1.fails}'); sys.exit(bool(T1.fails))
