"""E-0186 addendum B CPU checks (codec186 = the E-0185 deployed codec, reused code):
  B1 codec186.fit_codes == E-0067 statecodecs.fit_codes, bitwise (statequant stubbed: only _half is used, = the engine's _half)
  B2 codec186.HX.write == E-0187 replay187 run_chunk 'HX' layout, bitwise at every encode (input om and decoded O'), widths 2/3/4/6/8,
     K = V = 128, real dither keys (layer 3), 12 writes, random GDN inputs and a random fp8 PW-queue boundary (replay187.Codec.trace)
  B3 tiny Qwen3.5 model with K = V = 128 heads, run_history with codec hx (4, 3, 2 bit, exact pre-window): parity, F reproduces EX, R0 > 0, X/R/Xw energy matched,
     (R0 arms row vs record row reported only: batch-8 vs batch-1 forwards differ in the real RTN runs too)
usage: python test186b.py REFDIR   (REFDIR holds E-0067 statecodecs.py and E-0187 replay187.py, unmodified copies)"""
import sys, os, types, importlib
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); REF = sys.argv[1]
sys.path.insert(0, HERE)
import codec186 as C6, dithlib170
RES = []


def check(name, ok, info=''):
    RES.append((name, bool(ok))); print(('PASS ' if ok else 'FAIL ') + name + ('  ' + str(info) if info else ''), flush=True)


# statequant stub (not on this cluster): statecodecs imports GGA / PureWrite / Schedule (class bases, unused by fit_codes) and _half
sq = types.ModuleType('statequant'); me = types.ModuleType('statequant.methods_ext'); g = types.ModuleType('statequant.methods_ext.gga')
sc = types.ModuleType('statequant.schedule'); st = types.ModuleType('statequant.step_quant')
g.GGA = type('GGA', (), {}); g.PureWrite = type('PureWrite', (), {}); sc.Schedule = type('Schedule', (), {}); st._half = C6._half
for n_, m_ in [('statequant', sq), ('statequant.methods_ext', me), ('statequant.methods_ext.gga', g), ('statequant.schedule', sc), ('statequant.step_quant', st)]:
    sys.modules[n_] = m_
sys.path.insert(0, REF)
SC = importlib.import_module('statecodecs')
R7 = importlib.import_module('replay187')


def b1():
    gen = torch.Generator().manual_seed(0); ok = True; n = 0
    for trial in range(4):
        x = torch.randn(2, 10, 128, 128, generator=gen) * (10 ** (trial - 2)); x[:, 0, :, :3] = 0
        bits = torch.tensor([2, 3, 4, 6, 8, 2, 3, 4, 16, 2]); w = torch.rand(10, 128, generator=gen) + 0.1
        a = SC.fit_codes(x, bits, w, 32, None); b = C6.fit_codes(x, bits, w, 32, None)
        ok &= all(torch.equal(p, q) for p, q in zip(a, b)); n += 1
    check('B1 fit_codes == E-0067 statecodecs.fit_codes (bitwise, 4 trials x 10 heads)', ok)


def b2():
    T, NL, H, Hk, K, V = 12, 4, 4, 2, 128, 128; L = 3
    gen = torch.Generator().manual_seed(1)
    inp = dict(q=torch.randn(T, NL, Hk, K, generator=gen), k=torch.randn(T, NL, Hk, K, generator=gen), v=torch.randn(T, NL, H, V, generator=gen),
               g=-torch.rand(T, NL, H, generator=gen) * 0.3, b=torch.rand(T, NL, H, generator=gen))
    own = torch.tensor([2, 3, 4, 2]); wts = torch.rand(H, K, generator=gen) + 0.5
    def f8(x):
        s = x.abs().amax(-1) / 448.0; return (x / s[..., None]).to(torch.float8_e4m3fn).view(torch.uint8), s
    init = []
    for j in range(NL):
        qp, qps = f8(torch.randn(8, H, K, generator=gen) * 0.1); qv, qvs = f8(torch.randn(8, H, V, generator=gen))
        init.append(dict(O0=torch.randn(H, K, V, generator=gen), qp=qp, qps=qps, qv=qv, qvs=qvs, TT0=37))
    R = dict(T=T, NL=NL, H=H, Hk=Hk, layers=[dict(l2=True, bits=own, w=wts) for _ in range(NL)], inputs=inp, init=init, snap={})
    sys.modules['statecodecs'] = SC; sys.modules['dithlib170'] = dithlib170
    cod = R7.Codec(); cod.trace = []; keys = []
    heads = [(L, h) for h in range(H)]
    R7.run_chunk(R, None, heads, cod, torch.device('cpu'), ['HX'], tk=keys)
    tr = dict(zip([k_[:2] for k_ in keys], cod.trace))                     # (layout, step) -> (fit input, decoded)
    W_ = R7.WIDTHS; NW = len(W_); ok = True; worst = 0.0
    X = R7.prep(inp, heads, Hk, H, torch.device('cpu'), True)
    dq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]
    P0 = torch.stack([dq(init[L]['qp'][:, h], init[L]['qps'][:, h]) for h in range(H)]); V0 = torch.stack([dq(init[L]['qv'][:, h], init[L]['qvs'][:, h]) for h in range(H)])
    for wi, w in enumerate(W_):
        rows = [h * NW + wi for h in range(H)]
        hx = C6.HX(H, K, V, w, torch.device('cpu'), w=wts)
        O0 = init[L]['O0'].clone()
        if ('HX', -1) in tr:                                                # boundary re-encode of non-own widths (replay187: phase TT0 - 1)
            nown = [h for h in range(H) if int(own[h]) != w]
            idx = [i for i, (h, ww) in enumerate([(h, ww) for h in range(H) for ww in W_]) if int(own[h]) != ww]
            dec = tr[('HX', -1)][1]
            for h in nown: O0[h] = dec[idx.index(h * NW + wi)]
        hx.init(L, O0[None]); hx.st[L]['P'] = P0[None].clone(); hx.st[L]['Vq'] = V0[None].clone()
        for i in range(T):
            hx.write(L, X['k'][i][None], X['v'][i][None], X['a'][i][None], X['b'][i][None], 37 + i)
            ref_in, ref_dec = tr[('HX', i)]
            mine = hx.st[L]['O'][0]
            e = (mine - ref_dec[rows]).abs().max().item(); worst = max(worst, e); ok &= e == 0.0
    check('B2 HX write == replay187 HX layout (bitwise decoded O\' at 12 writes x widths 2/3/4/6/8, dither on width 2)', ok, f'max abs diff {worst}')


def b3():
    import h186 as HK, run186 as RU, test186 as T6
    RU.DEV = 'cpu'; HK.HOR = 8; HK.RING = 8
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM          # tiny, but the real head geometry K = V = 128 (2-bit group 32 + dither)
    torch.manual_seed(0)
    c = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, layer_types=['linear_attention'] * 3 + ['full_attention'],
                          num_attention_heads=2, num_key_value_heads=1, head_dim=32, linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=1,
                          linear_num_value_heads=2, linear_conv_kernel_dim=4)
    m = Qwen3_5ForCausalLM(c).float().eval()
    with torch.no_grad():
        for _, mod in HK.mixers(m):
            if hasattr(mod, 'A_log'): mod.A_log.data = torch.log(torch.rand_like(mod.A_log) * 0.5 + 0.05)
    for bits in (4, 3, 2):
        hk = HK.install(m, 'cpu', bits); hk.codec = 'hx'; hk.hx = C6.HX(hk.H, hk.Kr, hk.Vd, bits, 'cpu')
        with torch.inference_mode():
            res = RU.run_history(m, hk, T6.hist(n=40), bits, n0=12, Wn=8, parity=True, seed=3, prefix_bits=0)
        km = res['kl_mean']; S = {k: torch.tensor(v) for k, v in res['stats'].items()}; ki = {k: i for i, k in enumerate(HK.STAT_KEYS)}
        rr = {k: float(S[k][:, ki['removed']].sum() / S[k][:, ki['target']].sum()) for k in ('X', 'R', 'Xw')}
        check(f'B3 tiny qwen hx {bits} bit: parity, F == EX, R0 > 0, X/R/Xw removed/target within 5 % (ana186 ENERGY)',
              res['parity']['bitwise'] and km['F'] <= 1e-6 * km['R0'] + 1e-12 and km['R0'] > 0 and all(abs(v - 1) < 0.05 for v in rr.values()),
              (km['R0'], km['F'], rr, 'r0 batch vs record (not a gate; real RTN runs 6-16)', res['r0_batch_vs_record_maxabs']))
        for mod in [x for _, x in HK.mixers(m)]: mod._forward_pre_hooks.clear()
        importlib.import_module(type(HK.mixers(m)[0][1]).__module__).torch_recurrent_gated_delta_rule = hk.orig


b1(); b2(); b3()
print('ALL PASS' if all(o for _, o in RES) else 'SOME FAIL', sum(o for _, o in RES), '/', len(RES))
