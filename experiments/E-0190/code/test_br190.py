"""CPU test of the driver glue br190.py (no model, no GPU): the real br190 / br185 / br184q / ls126 / d170 code on a 2-layer stand-in engine whose kernels are the sources run by trishim190.
Reference = br184q.step_ls_q (the step of the step-6b runs) on the same inputs. Rows: 0 HX | 1 'rsr' at step 2 | 2 'rsrflip' at step 2 | 3 'stopq' at step 1 | 4 'rsr' at step 2, ends after step 3.
usage: test_br190.py [TABLE.npz]     (env187; E93_MF is set here)"""
import os, sys, json, types, tempfile
os.environ['E93_MF'] = '5'; MF = 5; T_ = 5; TB = sys.argv[1] if len(sys.argv) > 1 else ''; D = tempfile.mkdtemp(); sys.argv = ['br190.py', '--spec', D + '/s.json', '--out', D + '/o.jsonl']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.cuda.synchronize = lambda *a: None
import test190s1 as T1, trishim190 as TS
NL, H, Hk, K, V = 2, 8, 4, 128, 128; UT = T1.tables(TB, NL, H) if not TB else torch.tensor(np.load(TB)['UT'])[:, :NL, :H]; np.savez(D + '/tab.npz', UT=UT.numpy(), kinds=np.array(['RSR-W', 'FLIP']), fit_rids=np.arange(24)); os.environ['E190_TAB'] = D + '/tab.npz'
import br190 as B9, br184q, br184b, ls126, d170, engine98y
ms = TS.load_mods(); BITS = [[2, 3, 4, 6, 8, 2, 3, 2], [8, 2, 2, 4, 6, 3, 2, 4]]; PER = ms.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max'])
SCH = {1: [[2, ['rsr']]], 2: [[2, ['rsrflip']]], 3: [[1, ['stopq']]], 4: [[2, ['rsr']]]}; q_step = ls126.step_ls


class Eng:
    """what br190 needs of the engine: .dev, .state_store.lay, .step(sl, toks, m)"""
    def __init__(s): s.dev = torch.device('cpu'); s.lay = {}; s.state_store = types.SimpleNamespace(lay=s.lay, dev=s.dev); s.n = 0
    def step(s, sl, toks, m=None):
        s.o = []
        for j, d in sl.state['S'].items():
            inp = T1.inputs(MF, H, Hk, s.dev, 100 * s.n + j); o = torch.zeros(MF * H, V, dtype=torch.bfloat16)
            ls126.step_ls(ms.gdn126s, None, j, *inp, o, s.lay[j], d, s.SS, True, MF, H, Hk, K, V, 8, 4, {}, PER); s.o.append(o.view(MF, -1))
        s.n += 1; return s.o


def world():
    e = Eng(); S = {}; ls126._C.clear()
    for j in range(NL): e.lay[j], d = T1.make_layer(BITS[j], MF, e.dev, 20 + j); S[j] = dict(d, f32=torch.zeros(MF, H, K, V), mode=torch.ones(MF, dtype=torch.int32))
    e.SS = torch.zeros(MF, H, K, V); d170.TT = torch.arange(MF, dtype=torch.int32) + 40; d170.SB = d170.TT; d170.NLAY[0] = NL; return e, types.SimpleNamespace(state=dict(S=S), items=[dict(_gen=[]) for _ in range(MF)])


def go(apply, sched):
    e, sl = world(); B9.EI.build = lambda *a, **k: (e, None)
    if apply is B9.apply190: B9.install(); B9.G9 = ms.gdn190r; B9.EI.build()
    else: ls126.step_ls = q_step
    log = []
    for n in range(T_):
        for it in sl.items:
            if it: it['_gen'].append(0)
        td = [(r, a) for r, sc in sched.items() for t, a in sc if t == n + 1 and sl.items[r]]
        if td: apply(e, sl, td, {}, None)
        log.append(dict(o=[x.clone() for x in e.step(sl, None, MF)], S={(j, k): v.clone() for j, d in sl.state['S'].items() for k, v in d.items()}, tt=d170.TT.clone()))
        if n == 3: sl.items[4] = None
    return log, sl, e


base = B9._apply; ref, _, _ = go(base, {3: SCH[3]}); new, sl, e = go(B9.apply190, SCH); ck = T1.check; same = lambda n, r, ks: all(torch.equal(T1.raw(ref[n]['S'][j, k])[r], T1.raw(new[n]['S'][j, k])[r]) for j in range(NL) for k in ks) and all(torch.equal(a[r], b[r]) for a, b in zip(ref[n]['o'], new[n]['o'])); AL = T1.NAMES + ('f32',)
ck(all(same(n, 0, AL + ('mode',)) for n in range(T_)), f'G1 HX row: state, queue, factors, output == br184q step in all {T_} steps'); ck(all(same(n, 3, ('f32', 'mode')) for n in range(T_)), 'G2 stopq (ST) row beside RSR rows: fp32 state and output == br184q step')
ck(all(same(0, r, AL + ('mode',)) for r in (1, 2, 4)), 'G3 rows with a later rsr action: identical before it'); ck(all(same(1, r, T1.NAMES[1:]) and not torch.equal(ref[1]['S'][j, 'codes'][r], new[1]['S'][j, 'codes'][r]) for r in (1, 2, 4) for j in range(NL)), 'G4 first RSR write: same output, queue and factors, other codes, on every layer')
ck(not same(2, 1, ('codes',)) and all(torch.equal(a['tt'], b['tt']) for a, b in zip(ref, new)), 'G5 later steps differ; the encode counts do not'); ck(not torch.equal(new[1]['S'][0, 'codes'][1], new[1]['S'][0, 'codes'][2]), 'G5 rsr and rsrflip rows choose other codes')
ck([int(new[3]['S'][0, 'mode'][r]) for r in range(5)] == [1, 2, 3, 0, 2] and int(new[4]['S'][1, 'mode'][4]) == 1 and B9.S.writes[4] == 3 and B9.S.writes[1] == 4 and list(B9.S.done) == [4], f'G6 modes; an ended row goes back to mode 1 with its counters frozen (writes {B9.S.writes})')
z = B9.S.done[4]; ck(z.shape == (NL, H, 3) and bool((z[..., 0] > 0).all()), f'G7 share of codes changed per write {z[..., 0].mean() / 3:.3f}, error energy x {z[..., 2].sum() / z[..., 1].sum():.2f} on this synthetic state')
B9.LAM = 0.0; lz, _, _ = go(B9.apply190, SCH); new = lz; ck(all(same(n, r, AL) for n in range(T_) for r in (0, 1, 2, 4)), 'G8 lam = 0: rsr / rsrflip rows == HX in every step, state and output')
try: B9.apply190(e, sl, [(3, ['rsr'])], {}, None); bad = True
except AssertionError: bad = False
ck(not bad, 'G9 rsr on a row that is not in the codec state is refused'); print('ALL PASS' if not T1.fails else f'FAILED {T1.fails}'); sys.exit(bool(T1.fails))
