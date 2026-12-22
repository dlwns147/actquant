"""E-0186 addendum C CPU tests (accum186, ana186c). usage: python test186c.py [OLD_CODE_DIR]   (OLD = the code before --accum, for the byte identity)
  C1 Accum on random tensors == brute force: explicit z_st from matrix products A_s .. A_{t+1} (fp64), removals recomputed; acc, accC, ind per head and segment
  C2 sign control: averaged over ALL 2^T sign patterns == the exact sum_t ||z_st||^2; relative sampling error vs number of replicas
  C3 tiny Qwen3.5 run_history (rtn 2 bit, hx 3 bit): --accum changes no other output; acc_0 == ||q^T (S'_codec - S'_exact shadow)||^2 with the shadow
     re-run from the captured raw R0 inputs; acc_m == explicit pair sums on captured E, bases, column order; live_R0 == acc_0, live_F ~ 0, live V == own shadow
  C4 without the flag the result JSON == the old code's, byte for byte (timings removed)
  C5 scorer: all four readings on synthetic scores; end to end on tiny outputs"""
import sys, os, json, itertools, importlib, subprocess, copy
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
CHILD = len(sys.argv) > 2 and sys.argv[1] == '--dump'
if CHILD: sys.path.insert(0, sys.argv[2])
import h186 as HK, run186 as RU, codec186 as C6
if not CHILD: import accum186 as AC
RES = []


def check(name, ok, info=''):
    RES.append(bool(ok)); print(('PASS ' if ok else 'FAIL ') + name + ('  ' + str(info) if info != '' else ''), flush=True)


def Amat(k, la, be): return la.double().exp() * (torch.eye(k.numel(), dtype=torch.float64) - be.double() * torch.outer(k.double(), k.double()))


def brute(q, k, la, be, Es, n0):
    """q, k [T+1, H, K], la, be [T+1, H] for steps n0 .. n0+T; Es {name: [T, H, K, V]} (fp64) -> acc, ind [name][seg, H] by explicit pairs"""
    T, H = Es['0'].shape[:2]; acc = {m: torch.zeros(3, H, dtype=torch.float64) for m in Es}; ind = {m: torch.zeros(3, H, dtype=torch.float64) for m in Es}
    for h in range(H):
        A = [Amat(k[t, h], la[t, h], be[t, h]) for t in range(T + 1)]
        for s in range(1, T + 1):
            g = 0 if s <= 64 else 1 if s <= 128 else 2; v = q[s, h].double(); G = {}
            for t in range(s - 1, -1, -1): v = A[t + 1].T @ v; G[t] = v          # g_{t,s} = A_{t+1}^T .. A_s^T q_s
            for m, E in Es.items():
                z = torch.stack([G[t] @ E[t, h] for t in range(s)]); acc[m][g, h] += z.sum(0).pow(2).sum(); ind[m][g, h] += z.pow(2).sum()
    return acc, ind


def cmp(name, ac, j, acc, ind, tol):
    """error relative to the head's no-removal value of the same family (an arm that removes almost everything leaves fp32 rounding of U - C)"""
    ky = {n: i for i, n in enumerate(AC.KEYS)}; w = 0.0; by = {}
    for m in acc:
        for fam, ref in (('acc', acc), ('ind', ind)) if not m.startswith('C') else (('accC', acc),):
            a = ac[j, :, ky[f'{fam}_{m[1:] if m.startswith("C") else m}']]; b = ref[m]; e = float(((a - b).abs() / ref['0'].sum(0).clamp_min(1e-300)).max()); w = max(w, e); by[f'{fam}_{m}'] = f'{e:.0e}'
    check(name, w < tol, f'worst relative error {w:.1e} {by if w >= tol else ""}')


def rnd(T, H, K, V, seed):
    g = torch.Generator().manual_seed(seed); r = lambda *a: torch.randn(*a, generator=g)
    q = r(T + 1, H, K) / K ** .5; k = torch.nn.functional.normalize(r(T + 1, H, K), dim=-1); la = -torch.rand(T + 1, H, generator=g) * .1; be = torch.rand(T + 1, H, generator=g)
    return g, q, k, la, be, r(T, H, K, V)


def drive(A, q, k, la, be, E, bases, perm, signs=None):
    T = E.shape[0]; b = lambda x: x[None].expand(len(A.rows), *x.shape)
    for t in range(T + 1):
        A.read(0, A.n0 + t, b(q[t]), b(k[t]), b(la[t]), b(be[t]))
        if t < T: A.write(0, b(E[t]), torch.zeros(len(A.rows), *E[t].shape), bases[t], 1 / 16, perm, None if signs is None else signs[:, t])


def mkbases(g, T, H, K): return [{m: HK.rand_basis(H, K, max(K // 16, 1), g, 'cpu') for m in ('X', 'V', 'R', 'Xw')} for _ in range(T)]


def removals(E, bases, perm, rho=1 / 16):
    P = {m: [] for m in AC.ARMS}
    for t in range(E.shape[0]):
        e = E[t][None]; tg = rho * (e * e).sum((-2, -1))
        for m in ('X', 'R', 'Xw'): tg = torch.minimum(tg, HK.proj_energy(e, bases[t][m][None]))
        for m in AC.ARMS: P[m].append(HK.matched_removal(e, bases[t][m][None], tg, perm)[0][0])
    P = {m: torch.stack(v).double() for m, v in P.items()}; E = E.double()
    return {'0': E, **{m: E - P[m] for m in P}, **{'C' + m: P[m] for m in P}}


def c12():
    T, H, K, V = 140, 3, 32, 8; g, q, k, la, be, E = rnd(T, H, K, V, 0); B = mkbases(g, T, H, K); perm = torch.randperm(V, generator=g)
    A = AC.Accum(1, H, K, V, ['R0', 'EX'], 'cpu', 10); drive(A, q, k, la, be, E, B, perm)
    acc, ind = brute(q, k, la, be, removals(E, B, perm), 10); cmp('C1 accumulated and exact independent == brute-force pairs (140 writes, 3 segments)', A.out, 0, acc, ind, 1e-4)
    kn = AC.KEYS.index('n'); check('C1 read counts 64 / 64 / 12', A.out[0, :, kn, 0].tolist() == [64, 64, 12]); check('C1 live_R0 == acc_0', torch.allclose(A.live[0, :, 0], A.out[0, :, 1]))
    T, H, K, V = 7, 2, 32, 8; g, q, k, la, be, E = rnd(T, H, K, V, 1); B = mkbases(g, T, H, K); perm = torch.randperm(V, generator=g)
    pat = torch.tensor(list(itertools.product([-1., 1.], repeat=T)))[..., None].expand(-1, -1, H)
    A = AC.Accum(1, H, K, V, ['R0', 'EX'], 'cpu', 0, nrep=len(pat)); drive(A, q, k, la, be, E, B, perm, pat)
    ky = {n: i for i, n in enumerate(AC.KEYS)}; _, ind = brute(q, k, la, be, removals(E, B, perm), 0)
    w = max(float((A.out[0, 0, ky[f'sgn_{m}']] / ind[m][0] - 1).abs().max()) for m in ('0',) + AC.ARMS); check('C2 mean over all 128 sign patterns == exact sum ||z_st||^2', w < 1e-5, f'{w:.1e}')
    T, H, K, V = 256, 32, 32, 16; g, q, k, la, be, E = rnd(T, H, K, V, 2); B = mkbases(g, T, H, K); perm = torch.randperm(V, generator=g); la = la * .1
    A = AC.Accum(1, H, K, V, ['R0', 'EX'], 'cpu', 0, nrep=64); drive(A, q, k, la, be, E, B, perm); r = A.rep[0].sum(0); ex = A.out[0, :, ky['ind_0']].sum()
    sd = float(r[:, 0].std() / r[:, 0].mean()); sv = float((r[:, 2] / r[:, 0]).std()); z = float((r[:, 0].mean() / ex - 1) / (sd / 8))
    check('C2 random replicas unbiased (64 replicas, |z| < 4)', abs(z) < 4, dict(z=round(z, 2), rel_sd_one_replica=round(sd, 4), sd_dV_one_replica=round(sv, 4), rel_se={n: round(sd / n ** .5, 4) for n in (8, 16)}))


def tiny128(bits, codec):
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    torch.manual_seed(0); K = 128 if codec == 'hx' else 32
    c = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=['linear_attention'] * 3 + ['full_attention'], num_attention_heads=2,
                          num_key_value_heads=1, head_dim=32, linear_key_head_dim=K, linear_value_head_dim=K if codec == 'hx' else 16, linear_num_key_heads=1, linear_num_value_heads=2, linear_conv_kernel_dim=4)
    m = Qwen3_5ForCausalLM(c).float().eval()
    for _, mod in HK.mixers(m): mod.A_log.data = torch.log(torch.rand_like(mod.A_log) * .1 + .01)          # slow decay: many writes overlap in a read
    hk = HK.install(m, 'cpu', bits)
    if codec == 'hx': hk.codec = 'hx'; hk.hx = C6.HX(hk.H, hk.Kr, hk.Vd, bits, 'cpu')
    return m, hk


def hist(sd=1, n=40):
    g = torch.Generator().manual_seed(sd); r = lambda n: torch.randint(0, 128, (n,), generator=g).tolist(); return dict(iid=f'st182e|{sd}|mt', idx=sd, prompt_ids=r(5), gen_ids=r(n))


@torch.inference_mode()
def one(bits, codec, W=8, frac=True, sd=1, tap=None, **kw):
    RU.DEV = 'cpu'; HK.HOR = HK.RING = 8; HK.FRAC = frac; m, hk = tiny128(bits, codec)
    if tap is not None: tap(hk)
    r = RU.run_history(m, hk, hist(sd), bits, n0=12, Wn=W, parity=True, seed=3, prefix_bits=0, **kw)
    r['codec'] = codec; r['frac_match'] = frac; r['model'] = 'tiny'; r['wall'] = 1.0; hk.module.torch_recurrent_gated_delta_rule = hk.orig; return r


def strip(r): return json.dumps({k: v for k, v in r.items() if k not in ('time', 'steps_per_s_arms', 'accum')})


CASES = [(b, c, f) for b, c in ((2, 'rtn'), (3, 'hx')) for f in (False, True)]


def c3(bits, codec):
    W = 8; cap = {}
    def tap(hk):
        raw = {}; step, store, beg = hk.gdn_step, hk._store, hk.begin_step
        def st(query, key, value, g, beta, initial_state=None, **kw):
            if hk.mode == 'arms': raw.update(v=value.transpose(1, 2)[:, :, 0].float(), S0=initial_state.clone())
            return step(query, key, value, g, beta, initial_state=initial_state, **kw)
        def so(j, Sp, applyA, qv):
            r = store(j, Sp, applyA, qv)
            if hk.mode == 'arms':
                q, k, la, be = hk._qkab; cap[(j, hk.n)] = dict(q=q.clone(), k=k.clone(), la=la.clone(), be=be.clone(), v=raw['v'], S0=raw['S0'], Sp=Sp.clone(), Se=r[0].clone(), Q=r[1].clone(),
                                                               B=None if hk.B is None else {m: hk.B[m][j] for m in ('X', 'V', 'R', 'Xw')}, perm=getattr(hk, 'perm', None))
            return r
        hk.module.torch_recurrent_gated_delta_rule = st; hk._store = so
    r1 = one(bits, codec, W, accum=True, tap=tap); r0 = one(bits, codec, W); check(f'C3 {codec} --accum changes no other output (byte identity)', strip(r1) == strip(r0) and 'accum' not in r0)
    ac = torch.tensor(r1['accum']['out'], dtype=torch.float64); lv = torch.tensor(r1['accum']['live'], dtype=torch.float64); rows = r1['rows']; NL, H = r1['NL'], r1['H']; ky = {n: i for i, n in enumerate(AC.KEYS)}
    wsh = 0.0; noise = {}
    for j in range(NL):
        c = [cap[(j, 12 + t)] for t in range(W + 1)]
        for i, name in enumerate(rows):          # exact shadow of every row from its raw inputs (fp64) vs the state its reads used
            S = c[0]['S0'][i].double(); e = torch.zeros(H, dtype=torch.float64)
            for t in range(W + 1):
                k, v, a, b, q = (c[t][x][i].double() for x in ('k', 'v', 'la', 'be', 'q')); aS = a.exp()[:, None, None] * S
                S = aS + torch.einsum('hk,hv->hkv', k, b[:, None] * (v - torch.einsum('hk,hkv->hv', k, aS)))
                if t: e += torch.einsum('hk,hkv->hv', q, c[t]['Se'][i].double() - S).pow(2).sum(-1)
            ref = float(lv[j, 0, 0].sum()); wsh = max(wsh, float((lv[j, 0, i] - e).abs().max()) / ref)
            noise[(j, name)] = (float((lv[j, 0, i] - e).abs().max()) / ref, float(e.sum()) / ref)
            if name == 'R0': wsh = max(wsh, float((ac[j, 0, ky['acc_0']] - e).abs().max()) / ref)
        g = lambda x: torch.stack([y[x][0] for y in c]); E = torch.stack([y['Q'][0] - y['Sp'][0] for y in c[:W]])
        P = []; rho = max(r1['r'] / r1['Kr'], 0)
        for t in range(W): P.append(removals(E[t:t + 1], [c[t]['B']], c[t]['perm'], rho))
        acc, ind = brute(g('q'), g('k'), g('la'), g('be'), {m: torch.cat([p[m] for p in P]) for m in P[0]}, 12); cmp(f'C3 {codec} layer {j} acc / accC / ind == explicit pairs on captured R0 tensors', ac, j, acc, ind, 1e-4)
    # tolerance = what the model's own fp32 state rounding allows: the EX row (no codec) sits at noise = ||rounding||^2, cross term 2 sqrt(noise err^2)
    ok = all(d <= 2 * (4 * noise[(j, 'EX')][1] * e) ** .5 + 4 * noise[(j, 'EX')][1] + 1e-6 for (j, n), (d, e) in noise.items())
    check(f'C3 {codec} accumulated error (R0) and live error (all 8 rows) == state read minus exact shadow of the raw inputs, to the fp32 rounding of the EX row', ok and wsh < 1e-2, f'worst relative error {wsh:.1e}')
    print('   shadow (|live - shadow| / R0, shadow / R0):', {k: tuple(f'{x:.1e}' for x in v) for k, v in noise.items() if k[1] in ('R0', 'EX', 'V')})
    t = lv.sum((0, 1, 3)); check(f'C3 {codec} live F, EX ~ 0', float(max(t[rows.index('F')], t[rows.index('EX')]) / t[0]) < 1e-6)


def c5():
    import ana186c as AZ
    ci = lambda m, w=.05: dict(m=m, lo=m - w, hi=m + w, per_hist=[m] * 4)
    def S(kv_r, kv_h, a_r, i_r, a_h, i_h, gate=True):
        f = lambda kv, a, i: dict(iids=AZ.IIDS, gates_ok=gate, kl=dict(V_F=ci(kv)), full=dict(d_acc=dict(V=ci(a)), d_ind=dict(V=ci(i)), coherence={'0': ci(.6)})); return dict(rtn=f(kv_r, a_r, i_r), hx=f(kv_h, a_h, i_h))
    want = [('CANCELLATION SUPPORTED', S(.8, -2, -.3, -.3, .5, -.3)), ('CANCELLATION RETIRED', S(.8, -2, -.3, -.3, -.2, -.3)), ('CODEC ATTRIBUTION RETIRED', S(.8, .5, -.3, -.3, .5, -.3)), ('UNRESOLVED', S(.8, -2, .3, -.3, .5, -.3)),
            ('UNRESOLVED', S(.8, -.02, -.3, -.3, .5, -.3)), ('UNRESOLVED', S(.8, -2, -.3, -.3, .01, -.3)), ('UNRESOLVED (gate)', S(.8, -2, -.3, -.3, .5, -.3, False))]
    got = [AZ.reading(s)[0] for _, s in want]; check('C5 frozen readings', got == [w for w, _ in want], got)
    import tempfile; d = tempfile.mkdtemp()
    for c, b in (('rtn', 2), ('hx', 3)): open(f'{d}/{c}.jsonl', 'w').write(''.join(json.dumps(one(b, c, sd=i, accum=True)) + '\n' for i in (9, 10, 11, 12)))
    o = subprocess.run([sys.executable, f'{HERE}/ana186c.py', '--rtn', f'{d}/rtn.jsonl', '--hx', f'{d}/hx.jsonl', '--out', f'{d}/s.json'], capture_output=True, text=True); print(o.stdout, o.stderr[-1500:]); check('C5 scorer end to end', o.returncode == 0)


if __name__ == '__main__':
    if CHILD: print('DUMP' + json.dumps([strip(one(b, c, frac=f)) for b, c, f in CASES])); sys.exit(0)
    HK.FRAC = True; c12(); c3(2, 'rtn'); c3(3, 'hx')
    if len(sys.argv) > 1:
        o = subprocess.run([sys.executable, os.path.abspath(__file__), '--dump', os.path.abspath(sys.argv[1])], capture_output=True, text=True); L = [l for l in o.stdout.splitlines() if l.startswith('DUMP')]
        new = [strip(one(b, c, frac=f)) for b, c, f in CASES]; check('C4 flag off == code before --accum, byte for byte (rtn / hx x frac off / on)', bool(L) and json.loads(L[0][4:]) == new, o.stderr[-800:] if not L else f'{sum(map(len, new))} bytes')
    c5(); print('ALL PASS' if all(RES) else 'SOME FAIL', sum(RES), '/', len(RES)); sys.exit(not all(RES))
