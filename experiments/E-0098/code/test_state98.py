"""CPU known answers for state98 on a tiny random Qwen3.5 (6 layers: 3 GDN + 3 attention). Writes results/tests/state98_cpu.json; exit 1 on any failed check.
 1 fp32 batched = score98.lp_pass_cfg per trace (the A1-type static path): bitwise on a BF16 model, <= 5e-5 on an FP32 model.
 2 every state row: batched (3 traces x mixed KV specs) = each row alone, same tolerances.
 3 every state codec with fp KV vs HF generate with the trace tokens forced (tf5.py's decode-stepped path), fp32 model: near the float floor over the first 16 decoded tokens (< 1e-3 and < 0.1 x the codec's own effect there; the exact store rule is check 5);
   later the codec's rounding amplifies the float noise of the two attention paths (per step vs whole sequence), most with error feedback, so the full-length mean is only required below half the codec's own effect.
 4 the codecs change the log-probs against fp32_stepped; fp32_stepped stays at the float floor of fp32.
 5 identical recurrent inputs: the batched driver = the codec's own ops called one row, one token at a time (relative max difference <= 1e-5): the schedule / store rule itself."""
import json, os, random, sys, tempfile, contextlib
import torch, transformers as T
from transformers import AutoConfig, LogitsProcessorList
import score98 as S8, state98 as S

def tiny(dtype):
    c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
    tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 6; tc.layer_types = ['linear_attention', 'full_attention'] * 3
    tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
    torch.manual_seed(0); m = T.Qwen3_5ForCausalLM(tc).to(dtype).eval()
    for p in m.parameters(): p.data.normal_(0, 0.08); p.requires_grad_(False)
    return m, [i for i, t in enumerate(tc.layer_types) if t == 'full_attention']

def synthetic(model, n_gdn=3):
    """PACE48 calibrated on random ids; a random GGA plan (2 / 4 / 8-bit and fp16 pivot heads) in a temp file."""
    import statequant as sq, arms as A
    ids = torch.randint(0, 300, (2, 512), generator=torch.Generator().manual_seed(1))
    pace, _ = A.pace48_int8buf(model, ids)
    plan = {li: (torch.tensor([2, 4, 8, 16]), torch.linspace(0.5, 1.5, 32).repeat(4, 1)) for li in range(n_gdn)}
    fn = tempfile.mktemp(suffix='.pt', dir=os.environ.get('TMPDIR')); torch.save(dict(bits=4, pivots=1, group=32, candidates=None, plan=plan), fn)
    meth = {'S1_PACE48': pace, 'S2_GGA_PW': S.make_method('S2_GGA_PW', plan=fn), 'S3_GGA44': S.make_method('S3_GGA44', plan=fn)}
    os.remove(fn); return meth

def hf_forced(model, r, state, method):
    """tf5.py rule: HF generate at batch 1 with the trace token forced; HybridQuant through its own cache hooks."""
    import arms as A
    L = r['L']; gen = r['ids'][L:]; lp = []
    def force(input_ids, scores):
        n = input_ids.shape[1] - L; t = gen[n]; lp.append(torch.log_softmax(scores[0].float(), -1)[t]); out = torch.full_like(scores, float('-inf')); out[0, t] = 0.0; return out
    cache = A.make_cache(model)
    if state == 'HQ':
        from hybridquant.hooks import HybridQuantConfig, make_cache, quantized_cache
        bits, ef = r['hq']; cache = make_cache(model); ctx = quantized_cache(HybridQuantConfig.uniform(16, bits, state_group=128, state_error_feedback=ef))
    elif method is not None:
        import statequant as sq
        ctx = sq.apply(model, method)
    else: ctx = contextlib.nullcontext()
    x = torch.tensor([r['ids'][:L]])
    with torch.no_grad(), ctx:
        model.generate(x, attention_mask=torch.ones_like(x), past_key_values=cache, max_new_tokens=len(gen), min_new_tokens=len(gen), do_sample=False, pad_token_id=0, logits_processor=LogitsProcessorList([force]))
    return torch.stack(lp).double()

def op_rule(model, rows, state, method):
    """identical recurrent inputs to (a) state98's batched driver and (b) the codec's own wrapped ops called as a batch-1 decoder calls them: prompt once, then one token at a time. -> max |difference| per row."""
    import statequant as sq, statequant.patch as SP
    mod = S._gdn_module(model); lens = [len(r['ids']) for r in rows]; Tm = max(lens); B = len(rows)
    g_ = torch.Generator().manual_seed(7); rnd = lambda *s: torch.randn(*s, generator=g_)
    q, k, v = rnd(B, Tm, 2, 32), rnd(B, Tm, 2, 32), rnd(B, Tm, 4, 32); g = -torch.rand(B, Tm, 4, generator=g_) * 0.05; beta = torch.sigmoid(rnd(B, Tm, 4))
    li = 1; kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    with S._stepped(model, rows, state, method):
        SP._LAYER.set(li); mine = mod.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]
    out = []
    for b, r in enumerate(rows):
        L, T_ = r['L'], lens[b]; a = lambda x, i, j: x[b:b + 1, i:j]
        with (sq.apply(model, method) if method is not None else contextlib.nullcontext()):
            SP._LAYER.set(li)
            if state == 'HQ':
                from hybridquant.quant import QuantSpec, fake_quant
                bits, ef = r['hq']; res = [0.0]
                def store(St):
                    x = St.float() + res[0] if ef else St; qq = fake_quant(x, QuantSpec(bits, 128))
                    if ef: res[0] = x - qq
                    return qq
            else: store = lambda St: St
            o, St = mod.torch_chunk_gated_delta_rule(a(q, 0, L), a(k, 0, L), a(v, 0, L), g=a(g, 0, L), beta=a(beta, 0, L), initial_state=None, **kw)
            St = store(St); os_ = [o]
            for p in range(L, T_):
                o, St = mod.torch_recurrent_gated_delta_rule(a(q, p, p + 1), a(k, p, p + 1), a(v, p, p + 1), g=a(g, p, p + 1), beta=a(beta, p, p + 1), initial_state=St, **kw)
                St = store(St); os_.append(o)
        ref = torch.cat(os_, 1); out.append(float((mine[b, :T_] - ref[0]).abs().max() / ref.abs().max()))
    return out

def main():
    torch.set_num_threads(1)       # shared CPU: many threads thrash; also keeps CPU reductions in one order
    same = lambda a, b, tag: torch.equal(a, b) if tag == 'bfloat16' else float((a - b).abs().max()) <= 5e-5     # fp32: SIMD / scalar-tail rounding of elementwise CPU ops moves with the batch shape
    out, ok = {}, True
    def check(name, passed, **kw):
        nonlocal ok; out[name] = dict(passed=bool(passed), **kw); ok &= bool(passed); print(name, out[name], flush=True)
    rng = random.Random(0)
    tr = [dict(ids=[rng.randrange(300) for _ in range(L + n)], L=L) for L, n in ((70, 150), (40, 90), (101, 200))]
    states = ['fp32', 'fp32_stepped', 'S1_PACE48', 'S2_GGA_PW', 'S3_GGA44', 'HQ']
    for dtype in (torch.bfloat16, torch.float32):
        tag = str(dtype).split('.')[1]; model, att = tiny(dtype); meth = synthetic(model)
        specs = [S8.specs_static(att, [2] * 3, [3] * 3), S.kv_specs('A4', dict(s=64), att, 40), {att[j]: dict(kind='keepma', bk=2, bv=2, kper=2) for j in range(3)}]
        rows = [dict(tr[i], specs=specs[i], hq=h) for i, h in enumerate(((4, True), (8, False), (5, True)))]
        single = [S8.lp_pass_cfg(model, r['ids'], r['L'], r['specs']) for r in rows]
        got = S.lp_batch(model, rows, 'fp32')
        check(f'{tag}/fp32_batched_eq_score98', all(same(a, b, tag) for a, b in zip(got, single)), max_abs=max(float((a - b).abs().max()) for a, b in zip(got, single)))
        for st in states:
            m = meth.get(st); b = S.lp_batch(model, rows, st, m); one = [S.lp_batch(model, [r], st, m)[0] for r in rows]
            mx = max(float((a - c).abs().max()) for a, c in zip(b, one))
            check(f'{tag}/{st}/batched_eq_single', all(same(a, c, tag) for a, c in zip(b, one)), max_abs=mx)
            if st != 'fp32':
                ref = S.lp_batch(model, rows, 'fp32_stepped'); d = [float((a - c).abs().mean()) for a, c in zip(b, ref)]
                if st == 'fp32_stepped':
                    d = [float((a - c).abs().mean()) for a, c in zip(b, single)]; check(f'{tag}/stepped_floor_vs_chunk', max(d) < (0.05 if tag == 'bfloat16' else 1e-3), mean_abs=d)
                else: check(f'{tag}/{st}/codec_acts', min(d) > (0 if tag == 'bfloat16' else 1e-5), mean_abs=d)
            if tag == 'float32' and st != 'fp32':
                rel = op_rule(model, rows, st, m); check(f'{st}/op_rule_eq_own_decode', max(rel) <= 1e-5, max_rel=rel)
        if dtype == torch.float32:
            for st in states[1:]:
                m = meth.get(st); plain = [dict(r, specs={}) for r in rows]; mine = S.lp_batch(model, plain, st, m)
                hf = [hf_forced(model, r, st, m) for r in plain]
                mean = [float((a - c).abs().mean()) for a, c in zip(mine, hf)]; mx = [float((a - c).abs().max()) for a, c in zip(mine, hf)]
                nc = S.lp_batch(model, plain, 'fp32')
                off = [float((a - c).abs().mean()) for a, c in zip(nc, hf)]
                head = [float((a - c)[:16].abs().mean()) for a, c in zip(mine, hf)]; head_off = [float((a - c)[:16].abs().mean()) for a, c in zip(nc, hf)]
                codec = st != 'fp32_stepped'
                check(f'{st}/eq_hf_decode', max(head) < 1e-3 and (not codec or (all(x < 0.5 * y for x, y in zip(mean, off)) and all(x < 0.1 * y for x, y in zip(head, head_off)))), mean_abs=mean, max_abs=mx, head16_mean_abs=head, head16_nocodec=head_off, mean_abs_nocodec_vs_hf=off)
    model, att = tiny(torch.bfloat16); meth = synthetic(model)                  # SealKV (A6) pairing, at the head_dim-64 / T-64 setting of test_seal98 (head_dim 128 needs ~18 GB in the reference Viterbi)
    sp = dict(S.kv_specs('A6', dict(K=4, V=4), att, 40)[att[0]], T=64, sink=16, window=32)
    rows = [dict(r, specs={i: sp for i in att}) for r in (dict(ids=tr[1]['ids'][:100], L=40), dict(ids=tr[0]['ids'][:112], L=70))]      # short: the reference Viterbi is slow on CPU
    single = [S8.lp_pass_cfg(model, r['ids'], r['L'], r['specs']) for r in rows]
    check('seal/fp32_batched_eq_score98', all(torch.equal(a, b) for a, b in zip(S.lp_batch(model, rows), single)))
    b = S.lp_batch(model, rows, 'S1_PACE48', meth['S1_PACE48']); one = [S.lp_batch(model, [r], 'S1_PACE48', meth['S1_PACE48'])[0] for r in rows]
    check('seal/S1_PACE48/batched_eq_single', all(torch.equal(a, c) for a, c in zip(b, one)))
    os.makedirs(os.environ['E98'] + '/results/tests', exist_ok=True)
    json.dump(dict(passed=ok, checks=out), open(os.environ['E98'] + '/results/tests/state98_cpu.json', 'w'), indent=1)
    print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
if __name__ == '__main__': main()
