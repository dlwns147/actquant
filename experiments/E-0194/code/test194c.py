"""test194c.py: equality checks of lin194.py and compact194.py on real drivers, 16 slots, 8 rows. One process: model and engine are built once, every run gets a fresh slice, state and graph.
usage: test194c.py gpu [law] [codec]    (env187 and test194c.sh; E194_N = tokens, E194_TEST_S = seconds after which remaining runs are skipped and named)
       test194c.py cpu                  no GPU: real br185 / br190 / lin191 / lin194 / cmp191 / compact194 / engine98f._move / engine98i.RowView on a stand-in engine whose rows are computed one by one; compaction must be bit-exact
Rows: 0 1 2 4 sample freely (token ids), 3 5 6 7 are forced along recorded tokens (same input in every run: clean step-by-step log-probs). Rows 0 2 3 5 end early by n_end.
Runs, per state: plain (16 rows) | size8 = CONTROL: 8 rows from the first step, no move: batch size alone | moved: at step 40 every live row goes to another slot, still 16 rows: isolates the moves |
compact: 16 -> 8 rows at step 40, -> 4 rows once 4 are left (moves 3 rows). Law: lin191 and lin194 with LDf and L3. Codec: br190 (RSR), cmp191 (HX1017_u2).
Compared per row and step: a 64-bit fingerprint of all logits (exact), and log-probs at 512 ids. A free row counts up to the step that gave its first different token: after it the input is another text."""
import os, sys, json, time, tempfile
T0 = time.time(); D0 = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(os.path.dirname(D0)); MODE = sys.argv[1]; WANT = sys.argv[2:] or ['law', 'codec']; N = int(os.environ.get('E194_N', '160' if MODE == 'gpu' else '14')); MF = 16; FR = 40 if MODE == 'gpu' else 4
os.environ.update(E93_MF=str(MF), E190_LAM='32', E191_CMP='HX1017_u2', E191_LIN='LDf', E191_RSR='0'); sys.path[:0] = [D0, X + '/E-0191/code', X + '/E-0190/code', X + '/E-0190/codeq']; TMP = tempfile.mkdtemp(); sys.argv = ['test194c.py']
if MODE == 'cpu': os.environ['E126_ATTC'] = '0'     # no CUDA extension build
import torch, numpy as np
import compact194 as CP, br185 as BR
import br190 as BN, ls126, d170
EI = BR.EI; A = '/SSD/actquant_rloop/E-0191/'; ENDS = [N * 3 // 8, N, N // 2, N * 5 // 8, N, N * 3 // 4, N, N]; FREE = (0, 1, 2, 4); IDS = None; R = {}


def specs():
    if MODE == 'gpu': rows = json.load(open(A + 'specs/fLDf_0.json'))['rows'][:8]; rec = {json.loads(l)['rid']: json.loads(l)['gen'][:N] for l, _ in zip(open(A + 'out/f/fLDf_0.jsonl'), range(8))}
    else: rows = [dict(rid=f'n{i}', group='g', prompt_ids=list(range(5 + i, 20 + 2 * i)), kind='Q', t_b=1, seed=i, klref=None, meta={}) for i in range(8)]; rec = {x['rid']: [(37 * i + 11 * r) % 5000 for i in range(N)] for r, x in enumerate(rows)}
    for n, act, sch in (('law', ['stopq'], []), ('codec', [], [[1, ['rsr']]])): json.dump(dict(plan='HX1017', rows=[dict(x, actions=act, sched=sch, n_end=ENDS[i], after='free' if i in FREE else 'forced', hist=[] if i in FREE else rec[x['rid']]) for i, x in enumerate(rows)]), open(f'{TMP}/{n}.json', 'w'))


def one(name, script, spec, reset, env={}, **cfg):
    """one driver run through compact194; cfg empty = never compacted"""
    if time.time() - T0 > float(os.environ.get('E194_TEST_S', '330')): print(f'SKIPPED (time) {name}', flush=True); return
    global IDS
    reset(); os.environ.update(env); CP.CFG.update(sizes=[MF], frm=0, move_at=()); CP.CFG.update(cfg); F = {}
    def rec(n, live, lg):
        global IDS
        x = lg[torch.tensor(live, device=lg.device)].float()
        if IDS is None: IDS = torch.linspace(0, x.shape[1] - 1, 512).long()
        w = torch.arange(x.shape[1], device=x.device) * 2 + 1; h = (x.contiguous().view(torch.int32).long() * w).sum(1).tolist(); lp = torch.log_softmax(x, -1)[:, IDS.to(x.device)].cpu()
        for i, r in enumerate(live): F.setdefault(r, []).append((h[i], lp[i]))
    CP.CFG['rec'] = rec; t = time.time(); out = f'{TMP}/{name}.jsonl'.replace(' ', '_'); CP.run(script, ['--spec', f'{TMP}/{spec}.json', '--out', out]); J = [json.loads(l) for l in open(out)]
    R[name] = dict(F=F, gen=[x['gen'] for x in J], st=[x['st'] for x in J], out=out); print(f'=== {name}: {time.time() - t:.1f} s; {[e for e in CP.LOG[out]]}', flush=True)


def cmp(a, b):
    """a against b -> dict: first differing step, exact share, |delta log-prob| (max, 99 %, median) over the steps with the same input"""
    if a not in R or b not in R: return None
    A_, B_ = R[a], R[b]; q = dict(tok=0, rows=0, same=0, n=0, d=[], first=None, bad=[])
    for r in range(8):
        ga, gb = A_['gen'][r], B_['gen'][r]; q['rows'] += 1; d = next((i for i in range(min(len(ga), len(gb))) if ga[i] != gb[i]), None); q['tok'] += d is None and len(ga) == len(gb); fa, fb = A_['F'].get(r, []), B_['F'].get(r, []); k = min(len(fa), len(fb)) if d is None else min(d, len(fa), len(fb))
        if d is not None and r not in FREE: q['bad'].append(r)            # a forced row can never have other tokens
        for i in range(k):                                               # step i reads token i and gives token i + 1
            e = fa[i][0] == fb[i][0]; q['same'] += e; q['n'] += 1; q['d'].append(float((fa[i][1] - fb[i][1]).abs().max()))
            if not e and (q['first'] is None or i < q['first'][0]): q['first'] = (i, r)
    d = np.array(q.pop('d')); q.update(max=float(d.max()), p99=float(np.quantile(d, .99)), med=float(np.median(d))); return q


def report(pairs):
    """pairs: (label, a, b, control pair or None = must be exact in the cpu test)"""
    ok = True
    for lab, a, b, c in pairs:
        q = cmp(a, b)
        if q is None: print(f'{lab}: NOT RUN'); ok = False; continue
        s = f"{lab}: token ids equal in {q['tok']} of {q['rows']} rows; logits bit-equal in {q['same']} of {q['n']} row-steps, first difference (step, row) {q['first']}; |d log-prob| max {q['max']:.2e} 99% {q['p99']:.2e} median {q['med']:.2e}"
        if q['same'] == q['n'] and q['tok'] == q['rows']: v = 'EXACT'
        elif c is None: v = 'CONTROL (batch size alone)'
        else:
            z = cmp(*c); x = max(q['max'] / max(z['max'], 1e-12), q['p99'] / max(z['p99'], 1e-12)) if z else float('nan'); v = f'NOT EXACT, {x:.2f} x the control: ' + ('no larger than batch size alone' if x <= 1 else 'comparable (up to 2 x)' if x <= 2 else 'LARGER THAN THE CONTROL')
        if q['bad']: v += f"; FORCED ROWS WITH OTHER TOKENS {q['bad']}"
        ok &= not q['bad'] and (v == 'EXACT' or (MODE == 'gpu' and 'LARGER' not in v and 'nan' not in v)); print(s + '\n    -> ' + v, flush=True)
    return ok


def stats(a, b, k):
    """statistics files of br190 / cmp191: rows under the right name after moves"""
    if a not in R or b not in R: return True
    x, y = (np.load(R[n]['out'] + k) for n in (a, b)); d = {}
    for n in x.files:
        if x[n].dtype.kind in 'US': d[n] = bool((x[n] == y[n]).all())
        elif x[n].dtype.kind == 'i': d[n] = bool((x[n] == y[n]).all())
        else: d[n] = float(np.abs(x[n] - y[n]).max() / max(np.abs(y[n]).max(), 1e-30))
    good = all(v is True or (v is not False and v < 1e-2) for v in d.values()); print(f'statistics {k}, {a} against {b} (True = equal, number = largest relative difference): {d}' + ('' if good else '   <- WRONG')); return good


# ---------------------------------------------------------------- runs
def suite(reset):
    L1, L4, B, C = X + '/E-0191/code/lin191.py', D0 + '/lin194.py', X + '/E-0190/code/br190.py', X + '/E-0191/code/cmp191.py'; e = lambda n: dict(E191_LIN=n); CT = dict(sizes=[8]); MV = dict(move_at=(FR,)); CO = dict(sizes=[8, 4], frm=FR); P = []; ok = True
    if 'law' in WANT:
        one('lin191 LDf', L1, 'law', reset, e('LDf')); one('lin191 LDf size8', L1, 'law', reset, e('LDf'), **CT); one('lin194 LDf', L4, 'law', reset, e('LDf')); one('lin194 LDf moved', L4, 'law', reset, e('LDf'), **MV); one('lin194 LDf compact', L4, 'law', reset, e('LDf'), **CO)
        one('lin191 L3', L1, 'law', reset, e('L3')); one('lin194 L3', L4, 'law', reset, e('L3')); c = ('lin191 LDf size8', 'lin191 LDf')
        P += [('control: lin191 LDf, 8 against 16 rows', *c, None), ('(a) lin194 against lin191, LDf', 'lin194 LDf', 'lin191 LDf', c), ('(a) lin194 against lin191, L3', 'lin194 L3', 'lin191 L3', c), ('(b) lin194 LDf, moved only', 'lin194 LDf moved', 'lin194 LDf', c), ('(b) lin194 LDf, compacted', 'lin194 LDf compact', 'lin194 LDf', c)]
    if 'codec' in WANT:
        for n, s in (('br190', B), ('cmp191', C)):
            one(n, s, 'codec', reset); one(n + ' size8', s, 'codec', reset, **CT); one(n + ' moved', s, 'codec', reset, **MV); one(n + ' compact', s, 'codec', reset, **CO); c = (n + ' size8', n)
            P += [(f'control: {n}, 8 against 16 rows', *c, None), (f'(b) {n}, moved only', n + ' moved', n, c), (f'(b) {n}, compacted', n + ' compact', n, c)]
    if MODE == 'cpu' and 'law' in WANT: one('lin191 LDf compact', L1, 'law', reset, e('LDf'), **CO); P.append(('(b) lin191 LDf, compacted', 'lin191 LDf compact', 'lin191 LDf', c if 'codec' not in WANT else ('lin191 LDf size8', 'lin191 LDf')))
    print('\n---------------- RESULTS'); ok &= report(P)
    if 'codec' in WANT:
        for n in ('br190', 'cmp191'):
            for v in (' moved', ' compact'): ok &= stats(n + v, n, '.rsr.npz')
        for v in (' moved', ' compact'): ok &= stats('cmp191' + v, 'cmp191', '.cmp.npz')
    for n, x in R.items():
        for z in CP.LOG[x['out']]:
            if 'per_s' in z: print(f"speed {n}: {z['per_s']:.1f} steps/s on {z['rows']} slots ({z['steps']} steps)")
    print(('ALL WITHIN THE CRITERIA' if ok else 'SOMETHING FAILED OR WAS NOT RUN') + f', {time.time() - T0:.0f} s', flush=True); return ok


BASE = dict(build=EI.build, step=ls126.step_ls, apply=BR.apply185, inst=BN.install, retire=BN.retire)


def unpatch():
    EI.build, ls126.step_ls, BR.apply185, BN.install, BN.retire = (BASE[k] for k in ('build', 'step', 'apply', 'inst', 'retire')); sys.modules.pop('lin191', None); S = BN.S; S.active, S.writes, S.done, S.kind = {}, {}, {}, {}


def gpu():
    import contextlib, gc, types
    model, tok, rt, wck = BR.lib97.load(); he = BR.H.Engine(model); lab = BR.G98.resolve('K3P'); eng, ctx = BASE['build'](model, tok, he.att, *lab[:3], graph=True); null = types.SimpleNamespace(context=contextlib.nullcontext)
    BR.lib97.load = lambda *a: (model, tok, null, wck); BR.H = types.SimpleNamespace(Engine=lambda m: he); BASE['build'] = lambda *a, **k: (eng, contextlib.nullcontext)
    def reset():
        unpatch(); eng.__dict__.pop('step', None); eng.__dict__.pop('slice_cls', None); eng._slices = []; eng._cur_slice = None; eng._pool = None; ls126._C.clear(); gc.collect(); torch.cuda.empty_cache()
    print(f'[test194c] {torch.cuda.get_device_name()}, engine ready after {time.time() - T0:.0f} s', flush=True)
    with torch.no_grad(), rt.context(), ctx(): ok = suite(reset)
    print('graphs', eng.graph_info); return ok and eng.graph_info['failed'] is None


# ---------------------------------------------------------------- stand-in engine (no GPU)
def cpu():
    import types, contextlib, copy
    NS = types.SimpleNamespace; dev = torch.device('cpu'); NL, Hh, Hk, K = 24, 32, 16, 128; V_ = 248100; bas = torch.randn(V_, generator=torch.Generator().manual_seed(9)); g9 = BN.G9
    for n, f in dict(synchronize=lambda *a: None, mem_get_info=lambda *a: (2 ** 36, 2 ** 36), get_device_name=lambda *a: 'cpu', max_memory_allocated=lambda *a: 0, empty_cache=lambda: None).items(): setattr(torch.cuda, n, f)
    dig = lambda t: int((t.contiguous().view(torch.uint8).long() * (torch.arange(t.numel() * t.element_size()) % 8191 + 1)).sum()) % 1000003      # digest of one row's tensor
    class GS:
        @staticmethod
        def step(qc, kc, vc, gc, bc, o, L, d, SS, cls, l2, m, H_, Hk_, DK, DV, MM, NW=4, nw=None, per=None, mode=None, msel=-1, qsh=1, chk=False, tt=None, **k):
            assert mode.shape[0] == m == SS.shape[0]
            for r in range(m):
                if int(mode[r]) != msel: continue
                if msel == 0:
                    S_ = d['aux'].view(torch.float32).view(m, Hh, K, K)[r]; k_ = kc.view(m, Hk, K)[r].float(); k_ = (k_ / (k_.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 0); g = gc.view(m, Hh)[r].exp()[:, None, None]; b = bc.view(m, Hh)[r][:, None, None]
                    S_.copy_(g * (S_ - b * k_[..., None] * (k_[:, None] @ S_)) + b * k_[..., None] * vc.view(m, Hh, K)[r][:, None]); o.view(m, -1)[r] = S_[:, 0].reshape(-1)
                else:
                    d['codes'][r] = d['codes'][r] * 5 + int(tt[r]) + vc.view(m, -1)[r, :64].abs().mul(50).to(torch.uint8); SS[r] = d['codes'][r].float().mean() + vc.view(m, Hh, 1, K)[r]; d['qp'][r] = d['qp'][r].roll(1, 0) + 1; o.view(m, -1)[r] = SS[r, :, 0].reshape(-1)
    def rsr(L, d, SS, mode, tt, ut, st, lam, ly, dm):
        for r in range(mode.shape[0]):
            if int(mode[r]) >= 2: d['codes'][r] ^= int(tt[r]) * 3 + int(mode[r]); st[r] += (SS[r, :, 0, :3] * (int(tt[r]) + 1)).abs()
    def m0(L, d, Y, mode, tt, ly, dm):
        assert Y.shape[0] == mode.shape[0]
        for r in range(mode.shape[0]): Y[r] = d['codes'][r].float().sum() if int(mode[r]) >= 2 else 0
    def comp(L, d, SS, Y, kc, gc, bc, co, cs, mode, tt, kap, tau, ly, dm, l2, Hk_):
        assert cs.shape == (mode.shape[0], Hh, 5)
        for r in range(mode.shape[0]):
            if int(mode[r]) >= 2: SS[r] += Y[r] * co[:, :1, None]; cs[r, :, 0] += 1; cs[r, :, 1:] += int(d['codes'][r].sum()) % 7
    g9.step = rsr; import cmp191k; cmp191k.m0, cmp191k.comp = m0, comp; import br184b; br184b.eff_state = lambda ss, d, j, rows: d['codes'][rows].float().mean(1)[:, None, None, None] * .01 + torch.ones(len(rows), Hh, K, K) * .1
    EF = BR.EF
    class Slice:
        set_meta = EF.SliceF.set_meta
        def __init__(s, e, Tmax):
            s.e, s.items, s.done, s.rows, s.views, s.nsp = e, [None] * MF, {}, [None] * MF, {}, 1; s.lens = torch.zeros(MF, dtype=torch.long); s.lens_dev, s.toks_dev, s.done_dev = (torch.zeros(MF, dtype=torch.long) for _ in range(3)); s.meta_h = torch.zeros(1, MF, 3, dtype=torch.int32); s.meta_d = s.meta_h.clone()
            z = lambda *a, dt=torch.float32: torch.zeros(MF, *a, dtype=dt); s.cache = NS(layers=[NS(ak=z(64, dt=torch.uint8), av=z(64, dt=torch.uint8), wk=z(8), wv=z(8), lens=None), NS(conv_states=EF.InplaceDict({0: z(8)}), recurrent_states=EF.InplaceDict({0: None}))]); mode = torch.zeros(MF, dtype=torch.int32)
            s.state = dict(S={j: dict(codes=z(64, dt=torch.uint8), aux=z(8, dt=torch.float16), qp=z(8, Hh, 2, dt=torch.uint8), qps=z(8, Hh), qv=z(8, Hh, 2, dt=torch.uint8), qvs=z(8, Hh), f32=z(Hh, K, K), mode=mode) for j in range(NL)})
        def view(s, m): return s.views.setdefault(m, None) or s.views.__setitem__(m, EI.RowView(s, m)) or s.views[m]
        def join(s, r, c1, n):
            for a in (s.cache.layers[0].ak, s.cache.layers[0].av): a[r] = sum(c1) % 251
            s.cache.layers[1].conv_states[0][r] = float(sum(c1) % 97); s.rows[r] = {0: [[(3, 3, 1024)], [], 0]}; s.lens[r] = n; s.done[r] = 0
            for j, d in s.state['S'].items(): d['codes'][r] = (sum(c1) + j) % 256
            if d170.TT is None: d170.TT = torch.zeros(MF, dtype=torch.int32); d170.SB = d170.TT; d170.NLAY[0] = NL
            d170.TT[r] = 1 + r % 3
    class Eng:
        slice_cls = Slice; att, rec, pad_id, dev = [0], [1], 0, torch.device('cpu'); _move = EF.EngineF._move
        def __init__(s): s.state_store = NS(lay={j: NS(H=Hh, w=torch.ones(Hh, K), xcls=[]) for j in range(NL)}, dev=dev); s.stats = dict(moves=0); s.graph_info = None
        def prefill(s, ids): return ids, torch.sin(bas * (sum(ids) % 101)) * 9
        def step(s, sl, toks, m=None):
            v = sl.view(m); assert len(toks) == m; T = sl.lens[:m]; dgt = [0.] * m
            for j, d in v.state['S'].items():
                x = torch.sin((toks[:, None].double() + 1) * (j + 1) * (torch.arange(Hh * K) % 97 + 1) + T[:, None]).float(); kc = x[:, :Hk * K].reshape(-1, K); gc_ = -(x[:, :Hh].abs() * .1).reshape(-1); bc = x[:, :Hh].abs().reshape(-1); o = torch.zeros(m * Hh, K); SS = s.SS[:m]
                ls126.step_ls(GS, s.state_store, j, kc, kc, x.reshape(-1, K), gc_, bc, o, s.state_store.lay[j], d, SS, True, m, Hh, Hk, K, K, 8, 4, {}, None)
                for r in range(m): dgt[r] = (dgt[r] * 7 + float(o.view(m, -1)[r].double().sum()) + float(d['codes'][r].sum())) % 1009
            out = []
            for r in range(m):
                L = v.cache.layers; h = dgt[r] + dig(L[0].ak[r]) + float(L[1].conv_states[0][r].double().sum()) + int(T[r]) + int(sl.done.get(r, 0)) * 3 + int(sl.meta_h[0, r, 0]); out.append(torch.sin(bas * (h % 997)) * 9)
                if sl.items[r] is not None: sl.lens[r] += 1; sl.cache.layers[0].ak[r] = (sl.cache.layers[0].ak[r] * 3 + int(toks[r])) % 251; L[1].conv_states[0][r] += int(toks[r]) % 13; sl.done[r] = int(sl.lens[r]) // 4 * 4
            return torch.stack(out)
    SSf = torch.zeros(MF, Hh, K, K); tok = NS(convert_tokens_to_ids=lambda x: 248069, eos_token_id=248044)
    BR.lib97.load = lambda *a: (None, tok, NS(context=contextlib.nullcontext), None); BR.H = NS(Engine=lambda m: NS(att=[0])); BR.G98 = NS(resolve=lambda n: (None,) * 4); BR.EU = NS(bytes_row=lambda *a: 1.0)
    def build(*a, **k): e = Eng(); e.SS = SSf.zero_(); return e, contextlib.nullcontext
    BASE['build'] = build
    def reset(): unpatch(); ls126._C.clear(); d170.TT = None
    with torch.no_grad(): return suite(reset)


specs(); sys.exit(0 if (gpu() if MODE == 'gpu' else cpu()) else 1)
