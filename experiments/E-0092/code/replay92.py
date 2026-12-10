"""E-0092 gate 1 (codec correctness inside the running engine; venv). Engine = v92.build (the timed configuration:
TRITON_ATTN, block 16, no prefix caching, piecewise graphs, same scheduler) with the arm's KV map. Two requests (E-0085
MATH prompts of different lengths, greedy, max_tokens 700 / 560) run interleaved, so their K flushes (len % 128 == 0)
and V pops fall on different steps. For the watched layers, an outer wrapper of the attention forward (after vLLM's write,
attention and the hook's in-place quantization) does at EVERY step, for each request in the batch:
  1. feeds that request's new FP K / V (the `key`, `value` inputs vLLM wrote to the cache) into its own project
     TF5KIVIFakeCache (search_tf5 model/KIVICache.py, kv_rotation enabled; prefill = update(prompt), decode =
     update(token) + lazy_update), configured with that layer's bits / group sizes;
  2. reads the request's logical K / V slots [0, seq_len) from the paged cache through its block table (what attention
     reads at the next step) and compares them with the reference cache [quant | full]: number of differing elements,
     max abs difference, and elements more than 1 BF16 ulp apart.
Every request is checked at every step, including steps where only the OTHER request flushes. Rows are labelled with the
transition position: K-1 / K0 / K+1 (seq_len % 128 = 127 / 0 / 1), V-1 / V0 / V+1 (first V pop at seq_len 137), prefill, other.
python code/replay92.py --arm {w4kv4,w4kv3,w4kv2,mixed} --out <jsonl> [--gpu_util .3 --kv_gib 4]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v92, kvq
import torch

TF5 = '/SSD/actquant_rloop/work/search_tf5'
WATCH = (0, 1, 2, 3, 17, 35)
MIXED = lambda n: dict(k=[[[2, 32], [3, 64], [4, 128], [16, 128]][l % 4] for l in range(n)],
                      v=[[[3, 64], [2, 32], [16, 128], [4, 128]][l % 4] for l in range(n)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--gpu_util', type=float, default=0.3); ap.add_argument('--model', default=None); ap.add_argument('--kv_gib', type=float, default=4)
    a = ap.parse_args(); t0 = time.time()
    sys.path.insert(0, TF5)
    from model.kv_rotation import enable_kv_rotation
    enable_kv_rotation(parts='kv')
    import model.KIVICache as KC
    from model.tf5.caches import TF5KIVIFakeCache
    assert KC.fake_quant.__name__ == '_rotated_fake_quant'
    nl = json.load(open(f"{a.model or v92.W4}/config.json"))['num_hidden_layers']; watch = {l for l in WATCH if l < nl} | {nl - 1}
    arch_q = MIXED(nl) if a.arm == 'mixed' else dict(k=[[v92.ARMS[a.arm][1][0], 128]] * nl, v=[[v92.ARMS[a.arm][1][1], 128]] * nl)
    kvq.install_vllm('TRITON_ATTN')
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl as Impl
    inner = Impl.forward
    refs, rows, ST = {}, [], {'stamp': None, 'step': 0}

    def new_ref(l):
        kb, kg = arch_q['k'][l]; vb, vg = arch_q['v'][l]
        return TF5KIVIFakeCache(KC.KIVICacheConfig(k_bits=[kb], v_bits=[vb], k_group_size=[kg], v_group_size=[vg], k_quant_scheme='channel',
                                                   v_quant_scheme='token', residual_length=128, sink=8))

    def label(n):
        if n % 128 in (127, 0, 1) and n >= 127: return 'K' + {127: '-1', 0: '0', 1: '+1'}[n % 128]
        if n in (136, 137, 138): return 'V' + {136: '-1', 137: '0', 138: '+1'}[n]
        return 'other'

    def forward(self, layer, query, key, value, kv_cache, md, output, *x, **kw):
        out = inner(self, layer, query, key, value, kv_cache, md, output, *x, **kw)
        if md is None: return out
        l = kvq.layer_index(layer)
        if l not in watch: return out
        from vllm.forward_context import get_forward_context
        fc = get_forward_context()
        if ST['stamp'] is not fc: ST['stamp'] = fc; ST['step'] += 1
        kc, vc = kv_cache.transpose(1, 2).split(self.head_size, dim=-1); bs = kc.shape[1]
        nreq = md.seq_lens.shape[0]; qs = md.query_start_loc[:nreq + 1].tolist(); sl = md.seq_lens[:nreq].tolist()
        for i in range(nreq):
            q0, q1, n = qs[i], qs[i + 1], sl[i]
            if q1 <= q0: continue
            bt = md.block_table[i].long(); rid = int(bt[0])            # first block id identifies the request while it lives
            if q1 - q0 == n or (rid, l) not in refs:                  # prefill (fresh request)
                refs[(rid, l)] = new_ref(l)
            c = refs[(rid, l)]
            kn = key[q0:q1].transpose(0, 1)[None].contiguous(); vn = value[q0:q1].transpose(0, 1)[None].contiguous()
            c.update(kn, vn, 0)
            if q1 - q0 == 1: c.lazy_update(0)
            cat = lambda u, w: u if w is None else (w if u is None else torch.cat([u, w], 2))
            rk = cat(c.key_states_quant_trans_cache[0], c.key_states_full_cache[0])[0]
            rv = cat(c.value_states_quant_cache[0], c.value_states_full_cache[0])[0]
            p = torch.arange(n, device=bt.device); b, o = bt[p // bs], p % bs
            gk = kc[b, o].transpose(0, 1); gv = vc[b, o].transpose(0, 1)
            assert gk.shape == rk.shape == gv.shape == rv.shape, (gk.shape, rk.shape)
            r = dict(step=ST['step'], req=rid, layer=l, seq_len=n, q_len=q1 - q0, label='prefill' if q1 - q0 > 1 else label(n))
            for t, g, ref in (('K', gk, rk), ('V', gv, rv)):
                d = (g.float() - ref.float()).abs(); ulp = torch.finfo(torch.bfloat16).eps * ref.float().abs().clamp_min(2 ** -126)
                r[t + '_ndiff'] = int((g != ref).sum()); r[t + '_maxabs'] = float(d.max()); r[t + '_gt1ulp'] = int((d > ulp).sum())
            rows.append(r)
        return out
    forward._e92 = True
    Impl.forward = forward

    llm = v92.build('w4', gpu_util=a.gpu_util, kv_gib=a.kv_gib, max_model_len=4096, arch_q=arch_q, model=a.model)
    assert kvq.CFG['on']
    from vllm import SamplingParams
    items = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/../results/items/math.json'))
    pa, pb = sorted(items, key=lambda x: len(x['prompt_ids']))[0], sorted(items, key=lambda x: len(x['prompt_ids']))[-1]
    rows.clear(); refs.clear(); ST['step'] = 0
    outs = llm.generate([{'prompt_token_ids': pa['prompt_ids']}, {'prompt_token_ids': pb['prompt_ids']}],
                        [SamplingParams(temperature=0, max_tokens=700, ignore_eos=True), SamplingParams(temperature=0, max_tokens=560, ignore_eos=True)], use_tqdm=False)
    with open(a.out, 'w') as f:
        for r in rows: f.write(json.dumps(dict(arm=a.arm, **r)) + '\n')
    agg = {}
    for r in rows:
        g = agg.setdefault(r['label'], dict(n=0, K_ndiff=0, V_ndiff=0, K_gt1ulp=0, V_gt1ulp=0, K_maxabs=0., V_maxabs=0.))
        g['n'] += 1
        for k in ('K_ndiff', 'V_ndiff', 'K_gt1ulp', 'V_gt1ulp'): g[k] += r[k]
        for k in ('K_maxabs', 'V_maxabs'): g[k] = max(g[k], r[k])
    s = dict(arm=a.arm, model=a.model or v92.W4, rows=len(rows), steps=ST['step'], reqs=len({r['req'] for r in rows}), prompt_lens=[len(pa['prompt_ids']), len(pb['prompt_ids'])],
             gen=[len(o.outputs[0].token_ids) for o in outs], by_label=agg, pass_=all(r['K_ndiff'] == 0 and r['V_ndiff'] == 0 for r in rows) and len(rows) > 0,
             sec=time.time() - t0)
    print('SUMMARY ' + json.dumps(s), flush=True)
    json.dump(s, open(a.out.replace('.jsonl', '.summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
