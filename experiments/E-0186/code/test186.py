"""E-0186 CPU tests on tiny random models of the three architectures (fp32, transformers 5.26 torch paths; no GPU).
  T1 parity: hook 'off' path == native HF step, bitwise, 6 steps (each arch)
  T2 RTN: <= 2^b levels per group, |err| <= scale/2
  T3 transport: gdn_reads / decay_reads == explicit transition products
  T4 first consumer: perturbing one stored state by E at step n changes the layer's read at s > n by exactly E^T g_{n,s} (recorded reads)
  T5 arms: F reproduces EX (KL ~ 0), R0 differs; X / R / Xw remove the same energy (common target); Xw unread within the horizon;
     X removes more read energy than R; stats bookkeeping
usage: python test186.py"""
import sys, os, copy, math, traceback
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h186 as HK
import run186 as RU

RU.DEV = 'cpu'
HK.HOR = 8; HK.RING = 8
torch.manual_seed(0)
RES = []


def check(name, ok, info=''):
    RES.append((name, bool(ok))); print(('PASS ' if ok else 'FAIL ') + name + ('  ' + str(info) if info else ''), flush=True)


def res_capX(S, ki):
    return float(1 - S['X'][:, ki['read_rem']].sum() / S['X'][:, ki['readE']].sum())


def tiny(arch):
    if arch == 'qwen':
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        c = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                              layer_types=['linear_attention'] * 3 + ['full_attention'], num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                              linear_key_head_dim=32, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4)
        m = Qwen3_5ForCausalLM(c)
    elif arch == 'granite':
        from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM
        c = GraniteMoeHybridConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, layer_types=['mamba', 'attention', 'mamba'],
                                   num_attention_heads=2, num_key_value_heads=1, mamba_n_heads=4, mamba_d_head=32, mamba_d_state=32, mamba_n_groups=2,
                                   mamba_expand=2, num_local_experts=0, shared_intermediate_size=128, position_embedding_type='nope')
        m = GraniteMoeHybridForCausalLM(c)
    else:
        from transformers import NemotronHConfig, NemotronHForCausalLM
        c = NemotronHConfig(vocab_size=128, hidden_size=64, hybrid_override_pattern='M*-M', num_hidden_layers=4, mamba_num_heads=4, mamba_head_dim=32,
                            ssm_state_size=32, n_groups=2, expand=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32, intermediate_size=128)
        m = NemotronHForCausalLM(c)
    m = m.float().eval()
    with torch.no_grad():       # larger decays / state so quantisation residuals are visible on random weights
        for _, mod in HK.mixers(m):
            if hasattr(mod, 'A_log'): mod.A_log.data = torch.log(torch.rand_like(mod.A_log) * 0.5 + 0.05)
    return m


def hist(n=40, P=5):
    g = torch.Generator().manual_seed(1)
    return dict(iid='t', idx=0, prompt_ids=torch.randint(0, 128, (P,), generator=g).tolist(), gen_ids=torch.randint(0, 128, (n,), generator=g).tolist())


@torch.inference_mode()
def t1_parity(arch, m, hk):
    h = hist(); prompt = torch.tensor([h['prompt_ids']])
    hk.mode = 'off'; _, cache = RU.fwd(m, prompt, None)
    HK.quantise_cache(cache, hk, 4)
    out = {}
    for mode in ('native', 'off'):
        c = copy.deepcopy(cache); hk.mode = mode; L = []
        for i in range(6): hk.n = i; L.append(RU.fwd(m, h['gen_ids'][i], c)[0])
        out[mode] = torch.cat(L); out[mode + '_st'] = [x.clone() for x in HK.rec_states(c, hk)]
    eq = torch.equal(out['native'], out['off']) and all(torch.equal(a, b) for a, b in zip(out['native_st'], out['off_st']))
    check(f'T1 {arch} hook-off == native (logits + states, bitwise)', eq, float((out['native'] - out['off']).abs().max()))
    check(f'T1 {arch} hook path was called', hk.calls > 0, hk.calls)


def t2_rtn():
    S = torch.randn(3, 4, 32, 16)
    for b in (2, 4):
        Q = HK.rtn(S, b); mn = S.amin(-1, keepdim=True); mx = S.amax(-1, keepdim=True); s = (mx - mn) / (2 ** b - 1)
        lv = max(len(torch.unique(Q[i, j, k])) for i in range(3) for j in range(4) for k in range(32))
        check(f'T2 rtn {b}b levels <= {2 ** b} and |err| <= s/2', lv <= 2 ** b and bool(((Q - S).abs() <= s / 2 + 1e-6).all()), (lv, float(((Q - S).abs() / s).max())))


def t3_transport():
    Hh, n, K = 6, 3, 8
    q = torch.randn(Hh, n, K); k = torch.nn.functional.normalize(torch.randn(Hh, n, K), dim=-1); la = -torch.rand(Hh, n); be = torch.rand(Hh, n)
    G = HK.gdn_reads(q, k, la, be); err = 0
    for i in range(n):
        for s in range(Hh):
            v = q[s, i].clone()
            for u in range(s, -1, -1):
                A = la[u, i].exp() * (torch.eye(K) - be[u, i] * torch.outer(k[u, i], k[u, i])); v = A @ v
            err = max(err, float((G[i, s] - v).abs().max()))
    check('T3 gdn_reads == A_1..A_s q_s', err < 1e-5, err)
    Gd = HK.decay_reads(q, la); ref = torch.stack([torch.stack([q[s, i] * la[:s + 1, i].sum().exp() for s in range(Hh)]) for i in range(n)])
    check('T3 decay_reads == prod a * r_s', float((Gd - ref).abs().max()) < 1e-5)


@torch.inference_mode()
def t4_first_consumer(arch, m, hk):
    h = hist(); prompt = torch.tensor([h['prompt_ids']]); g = h['gen_ids']
    hk.mode = 'off'; hk.rec = {}; _, cache = RU.fwd(m, prompt, None)
    for i in range(4): hk.n = i; RU.fwd(m, g[i], cache)
    n = 4; hk.n = n; RU.fwd(m, g[n], cache)                     # write n
    j = 0; l = hk.layers[j]
    E = torch.randn(hk.H, hk.Kr, hk.Vd) * 0.1
    base = copy.deepcopy(cache); pert = copy.deepcopy(cache)
    st = pert.layers[l].recurrent_states[0]
    if hk.arch == 'gdn': st.add_(E[None])
    else: st.add_(E.transpose(-1, -2)[None])
    hk.capture = True; O = {}
    for name, c in (('base', base), ('pert', pert)):
        hk.rec_on = name == 'base'; L = []
        for s in range(n + 1, n + 4): hk.n = s; RU.fwd(m, g[s], c); L.append(hk.last_o[j][0].clone())
        O[name] = torch.stack(L)
    hk.capture = False; hk.rec_on = False
    dO = O['pert'] - O['base']                                  # [3, H, Vd]
    steps = list(range(n + 1, n + 4))
    if hk.arch == 'gdn':
        q = torch.stack([hk.rec[t][j]['q'][0] for t in steps]); k = torch.stack([hk.rec[t][j]['k'][0] for t in steps])
        la = torch.stack([hk.rec[t][j]['la'][0] for t in steps]); be = torch.stack([hk.rec[t][j]['b'][0] for t in steps])
        G = HK.gdn_reads(q, k, la, be)                          # [H, 3, K]
    else:
        grp = torch.arange(hk.H) // (hk.H // hk.G)
        C = torch.stack([hk.rec[t][j]['C'][0][grp] for t in steps]); la = torch.stack([hk.rec[t][j]['la'][0] for t in steps])
        G = HK.decay_reads(C, la)
    pred = torch.einsum('hsk,hkv->shv', G, E)
    rel = float((dO - pred).norm() / pred.norm())
    check(f'T4 {arch} first consumer + transport: delta read == E^T g (rel err)', rel < 1e-4, rel)
    hk.rec = {}


@torch.inference_mode()
def t5_arms(arch, m, hk):
    h = hist(n=40); n0, Wn = 12, 8
    res = RU.run_history(m, hk, h, 2, n0=n0, Wn=Wn, parity=True, seed=3)
    km = res['kl_mean']
    check(f'T5 {arch} parity inside run_history', res['parity']['bitwise'], res['parity'])
    check(f'T5 {arch} F reproduces EX (KL(EX||F) <= 1e-6 KL(EX||R0))', km['F'] <= 1e-6 * km['R0'] + 1e-12 and km['R0'] > 0, (km['F'], km['R0']))
    S = {k: torch.tensor(v) for k, v in res['stats'].items()}; ki = {k: i for i, k in enumerate(HK.STAT_KEYS)}
    rem = {k: float(S[k][:, ki['removed']].sum()) for k in ('X', 'R', 'Xw')}; tgt = {k: float(S[k][:, ki['target']].sum()) for k in ('X', 'R', 'Xw')}
    spread = max(rem.values()) / min(rem.values()) - 1
    check(f'T5 {arch} X/R/Xw removed energy equal (spread < 2 %) and == target', spread < 0.02 and all(abs(rem[k] / tgt[k] - 1) < 0.02 for k in rem), (rem, tgt))
    rf = {k: float(S[k][:, ki['read_dE']].sum() / S[k][:, ki['readE']].sum()) for k in ('X', 'R', 'Xw')}
    check(f'T5 {arch} read share removed: X > R, Xw ~ 0', rf['X'] > rf['R'] and rf['Xw'] < 1e-6, rf)
    e2F = float(S['F'][:, ki['e2']].sum()); remF = float(S['F'][:, ki['removed']].sum())
    check(f'T5 {arch} F removes all residual energy', abs(remF / e2F - 1) < 1e-6, (remF, e2F))
    A = torch.tensor(res['expA']); ka = {k: i for i, k in enumerate(HK.EXPA_KEYS)}
    check(f'T5 {arch} Exp A accumulated', float(A[..., ka['n']].sum()) > 0 and torch.isfinite(A).all(), float(A[..., ka['n']].sum()))
    U = torch.tensor(res['unc']).sum(0); uk = {k: i for i, k in enumerate(res['unc_keys'])}
    rr = {b: float(1 - U[uk[f'readrem_{b}u']] / U[uk['readE']]) for b in ('X', 'R', 'Xw')}
    check(f'T5 {arch} uncapped rank-r projection: read-error reduction X >= capped X, Xw ~ 0', rr['X'] >= res_capX(S, ki) - 1e-6 and abs(rr['Xw']) < 1e-5, rr)
    print('   kl_mean', {k: f'{v:.3e}' for k, v in km.items()}, 'r0 batch vs record', res['r0_batch_vs_record_maxabs'])


@torch.inference_mode()
def t6_score(arch, m, hk):
    import ana186 as AN
    rows = []
    for sd in range(3):
        h = hist(n=40); g = torch.Generator().manual_seed(10 + sd); h['gen_ids'] = torch.randint(0, 128, (40,), generator=g).tolist(); h['iid'] = f't{sd}'; h['idx'] = sd
        r = RU.run_history(m, hk, h, 2, n0=12, Wn=8, parity=sd == 0, seed=sd); r['model'] = arch; r['wall'] = 1.0; rows.append(r)
    o = AN.score(rows)
    check(f'T6 {arch} scorer runs; ENERGY + FLOOR + PAR gates pass on the tiny model', o['gates']['ENERGY'] and o['gates']['FLOOR'] and o['gates']['PAR'], (o['gates'], o['verdict']))


def main():
    t2_rtn(); t3_transport()
    for arch in ('qwen', 'granite', 'nemotron'):
        try:
            m = tiny(arch); hk = HK.install(m, 'cpu', 4)
            print(f'== {arch}: {hk.arch} layers {hk.layers} H {hk.H} Kr {hk.Kr} Vd {hk.Vd} G {hk.G} r {hk.r}', flush=True)
            t1_parity(arch, m, hk); t4_first_consumer(arch, m, hk); t5_arms(arch, m, hk); t6_score(arch, m, hk)
        except Exception:
            traceback.print_exc(); check(f'{arch} ran', False)
    n_ok = sum(o for _, o in RES); print(f'{n_ok}/{len(RES)} passed'); sys.exit(0 if n_ok == len(RES) else 1)


if __name__ == '__main__':
    main()
