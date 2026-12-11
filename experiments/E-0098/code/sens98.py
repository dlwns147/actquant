"""E-0098 exec_2: calibration profiles the published allocators need, measured on the 48 calibration traces (E-0097 calib48; W4 awqclipstd FAKE weights = value-equal to the packed ones, autograd-able).
Per sample: one window of `WIN` generated tokens of an fp trace (random start, seed 0). Quantizer = the engine's codec (KIVI groups of 32, Hadamard-rotated, as score98), widths 2 / 3 / 4.
  taylor   PM-KVQ (2505.18610 Eq 4-5; repo allocation/sensitivity.py) and MultiAlloc layer demand (Eq 8 = the same first-order term): mean |(Q_w(x) - x) * dL/dx| over the elements of K and of V of each attention layer, loss = LM loss of the window, averaged over samples.
           Positional interpolation (PM-KVQ 3.3): position ids scaled by PI (default 4: 2,048 tokens carry positions up to 8,192 as in the paper's effective_len) in this pass only.
  kvtuner  relative attention-output error ||o_q - o_fp|| / ||o_fp|| per layer and (K, V) pair; all layers use the pair together in one forward pass (errors accumulate across layers, KVTuner 5.3 calibration), o_fp = the sdpa output on the same (already perturbed) inputs.
  ma_curve MultiAlloc token profile: importance mass lost with k tokens kept per group of 128 (joint.py _evaluate_protection_curve score at 2 bits), summed over layers, mean over samples; k = 0..8.
Usage: sens98.py <n_samples limit (0 = all 48)>.  Output results/sens/sens.json."""
import json, os, sys, time, random, torch
import score98 as S8, hyb93hp as HP
from e61 import fq_masked, fq_asym
WIN, PI = 2048, 4; WIDTHS = (2, 3, 4); PAIRS = [(k, v) for k in WIDTHS for v in WIDTHS]
_M = dict(mode=None, store={}, spec=None)

def _wrap():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']
    def fn(module, q, k, v, mask, scaling=None, **kw):
        if _M['mode'] is None or module.layer_idx not in _M['att']: return prev(module, q, k, v, mask, scaling=scaling, **kw)
        li = module.layer_idx
        if _M['mode'] == 'taylor':
            k.retain_grad(); v.retain_grad(); q.retain_grad(); _M['store'][li] = (q, k, v); return prev(module, q, k, v, mask, scaling=scaling, **kw)
        if _M['mode'] == 'fd':
            if li == _M['fd_layer']: k = k + _M['fd_eps'] * _M['fd_dK']
            return prev(module, q, k, v, mask, scaling=scaling, **kw)
        if _M['mode'] == 'ma': _M['store'][li] = (q.detach(), k.detach(), v.detach()); return prev(module, q, k, v, mask, scaling=scaling, **kw)
        if _M['mode'] == 'kvt':
            o_fp, _ = prev(module, q, k, v, mask, scaling=scaling, **kw)
            kb, vb = _M['pair']; o_q = S8.spec_attn(q, k, v, scaling, dict(kind='static', bk=kb, bv=vb), 0)
            o_fp = o_fp.float(); err = (o_q.float() - o_fp).norm() / o_fp.norm().clamp_min(1e-9); _M['store'].setdefault(li, []).append(float(err)); return o_q, None
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn

def _fq(x, w, part):   # x [nkv, T, D] rotated BF16 -> dequantized BF16 (groups of 32; the tail < 32 stays fp)
    T32 = (x.shape[1] // 32) * 32; y = x.clone()
    if T32: y[:, :T32] = (fq_masked(x[None, :, :T32], w, 32, -2, None)[0] if part == 'K' else fq_asym(x[None, :, :T32], w, 32, -1)[0])
    return y

def _forward(model, ids, pos=None, grad=False):
    x = torch.tensor([ids], device=next(model.parameters()).device)
    kw = {} if pos is None else dict(position_ids=pos)
    h = model.model(input_ids=x, use_cache=False, **kw).last_hidden_state[0]
    lg = model.lm_head(h[:-1]).float(); return torch.nn.functional.cross_entropy(lg, x[0, 1:])

def taylor(model, ids, att):
    """-> {j: {w: [K term, V term]}} for one window, plus the ma_curve source (q, k, v of every layer)."""
    dev = next(model.parameters()).device; T = len(ids); _M.update(mode='taylor', store={}, att=set(att))
    pos = (torch.arange(T, device=dev) * PI)[None, None, :].expand(3, 1, T) if PI > 1 else None
    model.zero_grad(set_to_none=True); loss = _forward(model, ids, pos, True); loss.backward(); _M['mode'] = None
    out = {}; Hm = HP.hadamard(model.config.text_config.head_dim if hasattr(model.config, 'text_config') else model.config.head_dim, dev)
    with torch.no_grad():
        for j, li in enumerate(att):
            q, k, v = _M['store'][li]; Kr, Vr = HP.rot(k[0]), HP.rot(v[0]); gK, gV = k.grad[0].float() @ Hm, v.grad[0].float() @ Hm; out[j] = {}
            for w in WIDTHS:
                out[j][w] = [float(((_fq(Kr, w, 'K').float() - Kr.float()) * gK).abs().mean()), float(((_fq(Vr, w, 'V').float() - Vr.float()) * gV).abs().mean())]
    _M['store'] = {}; return out, float(loss)

@torch.no_grad()
def kvtuner(model, ids, att):
    res = {}; dev = next(model.parameters()).device; _M.update(mode='kvt', att=set(att))
    for pr in PAIRS:
        _M.update(pair=pr, store={}); x = torch.tensor([ids], device=dev); model.model(input_ids=x, use_cache=False); res[pr] = [float(sum(_M['store'][li]) / len(_M['store'][li])) for li in att]
    _M['mode'] = None; return res

@torch.no_grad()
def ma_curve(model, ids, att, group=128, kmax=8, bits=2):
    _M.update(mode='ma', store={}, att=set(att)); model.model(input_ids=torch.tensor([ids], device=next(model.parameters()).device), use_cache=False); _M['mode'] = None
    tot = torch.zeros(kmax + 1, dtype=torch.float64); rn = lambda x: (x.float() - x.float().median()) / (x.float().quantile(0.75) - x.float().quantile(0.25) + 1e-6)
    for li in att:
        q, k, v = _M['store'][li]; Kr, Vr = HP.rot(k[0]), HP.rot(v[0]); Kq, Vq = _fq(Kr, bits, 'K'), _fq(Vr, bits, 'V'); T = k.shape[-2]; D = k.shape[-1]; Hh = q.shape[1]
        base = 0.0; prot = torch.zeros(kmax + 1, dtype=torch.float64)
        for st in range(0, (T // group) * group, group):
            sl = slice(st, st + group)
            kn = k[0, :, sl].float().pow(2).mean(dim=(0, 2)).sqrt(); vn = v[0, :, sl].float().pow(2).mean(dim=(0, 2)).sqrt(); qn = q[0, :, sl].float().pow(2).mean(dim=(0, 2)).sqrt()
            ke = (Kr[:, sl].float() - Kq[:, sl].float()).pow(2).mean(dim=(0, 2)); ve = (Vr[:, sl].float() - Vq[:, sl].float()).pow(2).mean(dim=(0, 2))
            pos = torch.arange(st, st + group, device=k.device, dtype=torch.float32) / max(T - 1, 1); ce = torch.linspace(1.0, 0.0, steps=group, device=k.device)
            sc = (rn(kn) + rn(vn) + 0.5 * rn(qn) + 2.0 * rn(ke) + 2.0 * rn(ve) + 0.25 * rn(ce) + 0.1 * rn(pos)).clamp_min(0.0)
            top = torch.topk(sc, k=min(64, group)).values[:kmax].double().cpu(); base += float(top.sum()); cs = torch.cumsum(top, 0)
            prot[1:len(cs) + 1] += cs
            if len(cs) < kmax: prot[len(cs) + 1:] += cs[-1]
        tot += (base - prot).clamp_min(0) / T
    return [float(x) for x in tot]

def load_model():
    import arms68 as R
    model, tok = R.load_model(os.environ['M4B']); R.set_weights(model, 'awqgptq4')
    for p in model.parameters(): p.requires_grad_(False)
    model.model.layers[0].input_layernorm.weight.requires_grad_(True)       # enables the autograd graph (PM-KVQ sensitivity.py does the same)
    return model, tok

def main(lim):
    import hyb93b as H
    rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')]; its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
    model, tok = load_model(); att = H.Engine(model).att; _wrap(); S8._install(); rng = random.Random(0); order = list(range(len(rows))); order = order[:lim] if lim else order
    acc = {j: {w: [0.0, 0.0] for w in WIDTHS} for j in range(len(att))}; kvt = {pr: [0.0] * len(att) for pr in PAIRS}; mac = [0.0] * 9; n = 0; losses = []; t0 = time.time()
    for i in order:
        r = rows[i]; g = r['gen_ids']
        if len(g) < WIN + 1: continue
        s0 = rng.randrange(0, len(g) - WIN); ids = g[s0:s0 + WIN]
        tay, loss = taylor(model, ids, att); losses.append(loss)
        for j in tay:
            for w in WIDTHS:
                for p_ in (0, 1): acc[j][w][p_] += tay[j][w][p_]
        for pr, e in kvtuner(model, ids, att).items(): kvt[pr] = [a + b for a, b in zip(kvt[pr], e)]
        mac = [a + b for a, b in zip(mac, ma_curve(model, ids, att))]; n += 1; print('sample', n, r['id'], 'start', s0, 'loss', round(loss, 3), f'{time.time() - t0:.0f}s', flush=True)
    out = dict(n_samples=n, win=WIN, pi=PI, att=att, mean_window_loss=sum(losses) / max(n, 1),
               taylor={str(j): {str(w): dict(K=acc[j][w][0] / n, V=acc[j][w][1] / n) for w in WIDTHS} for j in acc}, kvtuner_err={str(j): {f'{pr[0]},{pr[1]}': kvt[pr][j] / n for pr in PAIRS} for j in range(len(att))}, ma_curve=[x / n for x in mac])
    os.makedirs(os.environ['E98'] + '/results/sens', exist_ok=True); json.dump(out, open(os.environ['E98'] + f'/results/sens/sens{"_smoke" if lim else ""}.json', 'w'), indent=1); print('DONE', n)

if __name__ == '__main__': main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
