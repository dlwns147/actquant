"""CPU test of brr190.py (no model, no GPU): real brr190 / br190 / br184q / ls126 / d170 / gdn190r code on the 2-layer stand-in of test_br190.py, plus one attention and two conv layers whose content depends on the row's own
outputs. Rows EX NONE ST KV BOTH COPY. usage: test_brr190.py [main|sync|phase ...] (default all; container, env187; as test_br190.py)"""
import os, sys, json, types, tempfile
os.environ['E93_MF'] = '6'; MF = 6; T0, TE = 3, 6; D = tempfile.mkdtemp(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.cuda.synchronize = lambda *a: None
import test190s1 as T1, trishim190 as TS
NL, H, Hk, K, V, VC = 2, 4, 2, 128, 128, 50; np.savez(D + '/tab.npz', UT=T1.tables('', NL, H).numpy(), kinds=np.array(['RSR-W', 'FLIP']), fit_rids=np.arange(24)); os.environ['E190_TAB'] = D + '/tab.npz'
import brr190 as R; R.NX = 2
import ls126, d170, engine98y, pre126, statecodecs as C
B9 = R.BN; ms = TS.load_mods(); BITS = [[2, 3, 4, 8], [2, 6, 2, 3]]; PER = ms.gdn126s.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); ck = T1.check
C.fit_codes = lambda x, bits, w, group=32, u=None: d170.fit_dither(x, bits, w, d170.CUR['layer'], d170.CUR['t'], d170.CUR['seed'], engine98y._fit0, group, u)
ARM = ['EX', 'NONE', 'ST', 'KV', 'BOTH', 'COPY']; hist = [1] * TE
rows = [dict(rid=a, prompt_ids=[1, 2], hist=hist, n_end=TE, klref=None if a == 'EX' else 'EX', meta=dict(arm=a, text='x'), sched=[[1, ['stopq' if a == 'EX' else 'rsr']]] + ([[T0, [f'restore:{a}:EX:NONE']]] if i > 1 else [])) for i, a in enumerate(ARM)]
rep = lambda x: x[:1].repeat(MF, *[1] * (x.dim() - 1)).contiguous()


class Eng:
    def __init__(s): s.dev = torch.device('cpu'); s.lay = {}; s.att = [2]; s.rec = [0, 1]; s.n = 0; s.state_store = types.SimpleNamespace(lay=s.lay, dev=s.dev, base=types.SimpleNamespace(_pd={}, plan={}, group=32))
    def step(s, sl, toks, m=None):
        o = []; kv = sl.cache.layers[2]
        for j, d in sl.state['S'].items():
            q, k, v, g, b = T1.inputs(1, H, Hk, s.dev, 100 * s.n + j); mix = (kv.wk.float().mean((1, 2, 3)) + sl.cache.layers[j].conv_states[0].float().mean((1, 2)))[:, None, None]     # values depend on the row's kv and conv carries
            vv = (v.float()[None] + mix).bfloat16().reshape(MF * H, V); inp = [x[None].expand(MF, *x.shape).reshape(-1, *x.shape[1:]).contiguous() for x in (q, k)] + [vv.contiguous()] + [x[None].expand(MF, *x.shape).reshape(-1).contiguous() for x in (g, b)]
            y = torch.zeros(MF * H, V, dtype=torch.bfloat16); ls126.step_ls(ms.gdn126s, None, j, *inp, y, s.lay[j], d, s.SS, True, MF, H, Hk, K, V, 8, 4, {}, PER); y = y.view(MF, -1).float(); o.append(y)
            c = sl.cache.layers[j].conv_states[0]; c.copy_(torch.cat([c[..., 1:], y[:, :16, None].bfloat16()], -1))
        p = s.n % 4; kv.wk[:, :, p] = o[0][:, :8].reshape(MF, 1, 8).bfloat16(); kv.wv[:, :, p] = o[1][:, :8].reshape(MF, 1, 8).bfloat16(); kv.ak[:, s.n] = (o[0][:, 9].abs() * 50).to(torch.uint8); kv.av[:, s.n] = (o[1][:, 9].abs() * 50).to(torch.uint8)
        s.n += 1; sl.lens += 1; return torch.cat(o, 1)[:, :VC] * 60 + kv.ak.float().sum(1, keepdim=True) * torch.linspace(0, .01, VC) + kv.av.float().sum(1, keepdim=True) * torch.linspace(0, .01, VC).flip(0)


def world():
    e = Eng(); S = {}; ls126._C.clear(); pre126._PL.clear(); R._scanned.clear(); R.P.update(groups=[], t=None, exact=[], left=0, err={}, sync_bytes=0, checks=[], fresh={}); B9.S.active, B9.S.writes, B9.S.done, B9.S.kind = {}, {}, {}, {}
    for j in range(NL):
        e.lay[j], d = T1.make_layer(BITS[j], 1, e.dev, 20 + j); S[j] = dict({n: rep(x) for n, x in d.items()}, f32=torch.zeros(MF, H, K, V), mode=torch.ones(MF, dtype=torch.int32)); e.state_store.base.plan[j] = (torch.tensor(BITS[j]), e.lay[j].w)
    e.SS = torch.zeros(MF, H, K, V); d170.TT = torch.full((MF,), 40, dtype=torch.int32); d170.SB = d170.TT; d170.NLAY[0] = NL; d170.CUR.update(layer=None, t=0, seed=0)
    bf = lambda *s: rep(torch.randn(1, *s, generator=torch.Generator().manual_seed(5))).bfloat16()
    lay = {j: types.SimpleNamespace(conv_states={0: bf(16, 4)}, recurrent_states={0: None}) for j in range(NL)}; lay[2] = types.SimpleNamespace(ak=torch.zeros(MF, 64, dtype=torch.uint8), av=torch.zeros(MF, 64, dtype=torch.uint8), wk=bf(1, 4, 8), wv=bf(1, 4, 8), lens=None)
    return e, types.SimpleNamespace(e=e, state=dict(S=S, Q={}), cache=types.SimpleNamespace(layers=lay), items=[dict(_gen=[1], next=1) for _ in range(MF)], lens=torch.full((MF,), 2), done={r: 0 for r in range(MF)}, rows=[{2: [[(3, 3, 64)], [], 0]} for _ in range(MF)], set_meta=lambda r: None)


b0, a0 = B9.EI.build, B9._apply


def go(spoil=None):
    e, sl = world(); B9.EI.build = lambda *a, **k: (e, None); R.BR.apply185 = a0; R.install(rows); B9.G9 = ms.gdn190r; B9.EI.build(); ref = [0] * MF; st = [[] for _ in rows]; idx = {x['rid']: r for r, x in enumerate(rows)}; snap = None
    for n in range(1, TE):
        if spoil: spoil(n, sl)
        td = [(r, a) for r, x in enumerate(rows) for t, a in x['sched'] if t == n]
        if td: R.BR.apply185(e, sl, td, idx, None)
        if n == T0: snap = [{w: {k: v.clone() for k, v in p.items()} for w, p in R.parts(sl, r).items()} for r in range(MF)]
        L = torch.log_softmax(e.step(sl, None, MF), -1); kl = (L[ref].exp() * (L[ref] - L)).sum(-1)
        for r in range(MF): st[r].append([0, 0, 0, 0, round(float(kl[r]), 4)]); sl.items[r]['_gen'].append(1)
    f = D + '/o.jsonl'; open(f, 'w').write('\n'.join(json.dumps(dict(rid=x['rid'], gen=hist, st=s, stat_from=0)) for x, s in zip(rows, st))); R.finish(rows, f); return np.load(f + '.kl.npz'), snap, os.path.exists(f)


W = sys.argv[1:] or ['main', 'sync', 'phase']; eq = lambda a, b, w: R.ndiff(snap[a][w], snap[b][w]) == 0
if 'main' in W:
    z, snap, left = go(); kl = z['kl']; ck(True, f'R1 all built-in asserts pass (checks at {list(z["checks"])})'); ck(not left and int(z['t']) == T0, 'R2 jsonl removed, npz written')
    ck(kl[1, :T0 - 1].max() > 0 and all((kl[r, :T0 - 1] == kl[1, :T0 - 1]).all() for r in range(2, MF)), 'R3 KL before the restore: rows equal NONE, not 0'); ck(kl[5, T0 - 1:].max() == 0 and kl[1, T0 - 1:].min() > 0, 'R4 COPY: KL 0 from the restore on, NONE is not')
    ck(eq(3, 0, 'kv') and eq(4, 0, 'kv') and eq(2, 1, 'kv') and not eq(1, 0, 'kv'), 'R5 kv bytes: KV, BOTH = EX; ST = NONE; NONE != EX'); ck(eq(2, 0, 'conv') and eq(4, 0, 'conv') and eq(3, 1, 'conv') and not eq(1, 0, 'conv'), 'R6 conv bytes: ST, BOTH = EX; KV = NONE'); ck(eq(2, 4, 'state') and eq(3, 1, 'state') and not eq(2, 1, 'state'), 'R7 state bytes: ST = BOTH; KV = NONE')
    e = z['state_err']; ck(np.isnan(e[3]).all() and (e[2] == e[4]).all() and (e[2] > 0).all(), f'R8 state error recorded: fresh write {e[2].mean():.2e}, NONE {e[1].mean():.2e} (synthetic state)')
if 'sync' in W:
    bad = lambda n, sl: sl.cache.layers[2].av[3].__setitem__(40, 7) if n == 2 else None
    try: go(bad); hit = False
    except AssertionError as x: hit = 'before the restore' in str(x)
    ck(hit, 'R9 one changed KV byte before the restore is refused'); R.SYNC = True; z2, snap, _ = go(bad); ck(int(z2['sync_bytes']) == 2 and eq(3, 0, 'kv') and eq(3, 1, 'state'), f'R10 BRR_SYNC counts it at both checks ({int(z2["sync_bytes"])}) and goes on'); R.SYNC = False
if 'phase' in W:
    f0 = C.fit_codes; C.fit_codes = lambda x, bits, w, group=32, u=None: (lambda t: (d170.CUR.update(t=t + 1), f0(x, bits, w, group, u), d170.CUR.update(t=t))[1])(d170.CUR['t'])
    try: go(); hit = False
    except AssertionError as x: hit = 'phase' in str(x)
    ck(hit, 'R11 a write with the wrong dither phase is refused')
print('ALL PASS' if not T1.fails else f'FAILED {T1.fails}'); sys.exit(bool(T1.fails))
