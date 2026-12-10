"""E-0093 step 13 acceptance of engine93hq (EnginePKQ) on Qwen3.5-4B with the awqclipstd W4 (E-0095), or a tiny random model (--tiny).
 arms: kv4 = W4 + KV4 (fp32 state); kv3 = W4 + KV3 bit planes (fp32 state); kv2p = W4 + KV2 + PACE48 (state fp32, codec fake).
 Same weights on both sides: 'fake' = nn.Linear with the fake BF16 awqclipstd weights, 'packed' = W4Linear (codes); the check
 that the dequantized packed matrices equal the fake ones bitwise is run first (wcheck).
 (a) stored values: rotated K / V of a real prefill, packed (quant_pack / bit planes) -> unpacked == e61 fq_masked / fq_asym;
     ref = EngineR (fake W, fake KV, rotated) B 1 vs pk1 = EnginePKQ (packed W, packed KV) B 1: logit gap before the first
     argmax divergence, argmax agreement, first divergence step, per prompt; tokens + top-2 margins -> outputs_<arm>.json.
 (b) pk1 vs EnginePKQ eager B 8 / 24 / 50 and graph B 50 (+ graph B 1): sha of every fp32 logits row, bitwise.
 Prompts: 4 single E-0090 items (length quantiles of the first 200) + 4 joined prompts of >= 2,300 / 3,500 / 5,000 / 8,000 tokens."""
import argparse, hashlib, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--tiny', action='store_true'); p.add_argument('--arm', default='kv2p', choices=['kv2p', 'kv3', 'kv4'])
p.add_argument('--n', type=int, default=1024); p.add_argument('--bs', default='8,24,50'); p.add_argument('--graph_bs', default='50,1')
p.add_argument('--w4', default=os.environ.get('W4Q', '/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors'))
p.add_argument('--out', required=True); p.add_argument('--device', default='cuda'); a = p.parse_args()
import arms as A, arms68 as R
import hyb93b as H, hyb93hp as HP, engine93hq as Q
DEV = a.device; torch.manual_seed(0); t00 = time.time(); bits = {'kv2p': 2, 'kv3': 3, 'kv4': 4}[a.arm]; pace_on = a.arm == 'kv2p'
if a.tiny:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    c = json.load(open('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B/config.json'))['text_config']
    c.update(num_hidden_layers=4, layer_types=c['layer_types'][:4], vocab_size=2048, mtp_num_hidden_layers=0); c.pop('model_type', None)
    c.update(hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=4,
             linear_num_value_heads=8, linear_key_head_dim=32, linear_value_head_dim=32)
    cfg = Qwen3_5TextConfig(**c); cfg._attn_implementation = 'sdpa'
    model = Qwen3_5ForCausalLM(cfg).to(DEV, torch.bfloat16).eval()
    g = torch.Generator().manual_seed(1); lens = [5, 21, 33, 64, 130, 200, 260, 300]
    tests = [torch.randint(10, 2048, (L,), generator=g).tolist() for L in lens]
    fill = [torch.randint(10, 2048, (int(torch.randint(3, 60, (1,), generator=g)),), generator=g).tolist() for _ in range(60)]
    pace = A.pace48_int8buf(model, torch.randint(10, 2048, (2, 256), generator=g).to(DEV))[0] if pace_on else None
    # tiny W4: RTN asym g128 codes of the random linears, written in the export layout (sv = 1); the fake weight := its dequant
    from safetensors.torch import save_file
    exp = {}
    for i, L in enumerate(model.model.layers):
        for n, m in L.named_modules():
            if isinstance(m, torch.nn.Linear) and m.in_features % 128 == 0 and not n.endswith(('in_proj_a', 'in_proj_b')):
                w = m.weight.data.float().reshape(-1, 128); mx, mn = w.amax(1, keepdim=True), w.amin(1, keepdim=True)
                sc = (mx - mn).clamp(min=1e-5) / 15; z = (-torch.round(mn / sc)).clamp_(0, 15); cq = torch.clamp(torch.round(w / sc) + z, 0, 15)
                o_, i_ = m.weight.shape; k = f'model.layers.{i}.{n}'
                exp[k + '.codes'] = (cq.reshape(o_, i_ // 8, 8).to(torch.int32) << torch.arange(0, 32, 4, device=DEV, dtype=torch.int32)).sum(-1, dtype=torch.int32).contiguous()
                exp[k + '.scale'] = sc.view(o_, -1).contiguous(); exp[k + '.zero'] = z.view(o_, -1).to(torch.uint8).contiguous()
                exp[k + '.sv'] = torch.ones(i_, device=DEV)
                m.weight.data = ((cq - z) * sc).reshape(o_, i_).to(torch.bfloat16)
    a.w4 = a.out + '.tinyw4.safetensors'; save_file({k: v.cpu() for k, v in exp.items()}, a.w4)
    tok = None
else:
    model, tok = R.load_model(os.environ['M4B']); R.set_weights(model, 'awqgptq4')      # $QW = the awqclipstd build
    pace = R.calibrate_pace(model, tok)[0] if pace_on else None
    its = json.load(open(os.environ['E90'] + '/results/items/items.json'))
    enc = lambda x: tok.apply_chat_template([{'role': 'user', 'content': x}], tokenize=False, add_generation_prompt=True, enable_thinking=True)  # noqa: E731
    allp = [tok(enc(x['user']))['input_ids'] for x in its[:200]]
    order = sorted(range(len(allp)), key=lambda i: len(allp[i])); pick = [order[int(q * (len(order) - 1))] for q in (0, .33, .67, 1)]
    tests = [allp[i] for i in pick]; used = set(pick); j = 0
    # exec_12 fix: items.json holds 200 items (the old code read its[200:] -> IndexError). Joined prompts cycle through the
    # 196 items not used as single prompts; consecutive joined prompts continue where the previous one stopped (wrapping).
    rest = [i for i in range(len(its)) if i not in used]
    for target in (2300, 3500, 5000, 8000):
        parts = []
        while True:
            parts.append(f'Problem {len(parts) + 1}:\n' + its[rest[j % len(rest)]]['user']); j += 1
            ids = tok(enc('Solve each of the following problems. Answer them in order.\n\n' + '\n\n'.join(parts)))['input_ids']
            if len(ids) >= target: break
        tests.append(ids)
    lens = [len(x) for x in tests]; fill = [allp[i] for i in range(len(allp)) if i not in used]
for q in model.parameters(): q.requires_grad_(False)
sw = Q.W4Swap(model, a.w4); wck = sw.check(); print('[acc13] wcheck', wck, flush=True)
rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
att = H.Engine(model).att; kvb = {i: bits for i in att}
Tmax = ((max(lens) + a.n + 64 + 511) // 512) * 512
res = dict(arm=a.arm, tiny=a.tiny, device=DEV, lens=lens, n=a.n, mf=H.MF, Tmax=Tmax, wcheck=wck, runs={}, w4=a.w4,
           state='fp32' + (' + PACE48 codec applied as fake (not packed)' if pace_on else ''))
gf = torch.Generator().manual_seed(7)


def sig(lg):
    x = lg.detach().float()
    t2 = torch.topk(x, 2)
    return hashlib.sha1(x.cpu().contiguous().numpy().tobytes()).hexdigest()[:16], int(t2.indices[0]), bool(torch.isnan(x).any()), float(t2.values[0] - t2.values[1])


def run(eng, B, keep=False):
    rec = {k: [] for k in range(8)}; lg_keep = {k: [] for k in range(8)}

    def on_step(it, n, lg, t):
        if it['key'] < 8:
            rec[it['key']].append(sig(lg))
            if keep: lg_keep[it['key']].append(lg.float().clone())
    items = [dict(ids=tests[k], cap=a.n, key=k) for k in range(8)]
    if B > 1:
        fl = [dict(ids=fill[j % len(fill)], cap=int(torch.randint(8, max(9, a.n // 3), (1,), generator=gf)), key=100 + j) for j in range((B - 8) * 6)]
        k0 = min(len(fl), B // 3); items = fl[:k0] + items + fl[k0:]
    t0 = time.time()
    with torch.no_grad(), rt.context():
        st = eng.run(items, B, Tmax, H.greedy, on_step=on_step, log=print)
    if DEV == 'cuda': torch.cuda.synchronize()
    print(f'[acc13] {type(eng).__name__} B={B} graph={getattr(eng, "use_graph", None)} wall {time.time() - t0:.0f}s calls {st["calls"]}', flush=True)
    return rec, lg_keep, dict(wall=time.time() - t0, calls=st['calls'])


# (a1) storage identity on rotated K / V of a real prefill (longest test prompt), first two attention layers
from e61 import fq_asym, fq_masked
sw.set('packed')
with torch.no_grad(), rt.context():
    c1, _ = HP.EngineR(model, kvb=kvb, pace_on=False).prefill(tests[7])
chk = {}
for i in att[:2]:
    K = HP.rot(c1.layers[i].keys[0]); V = HP.rot(c1.layers[i].values[0]); n = K.shape[1] // 32 * 32; K, V = K[:, :n], V[:, :n]
    k2 = Q.qunpack(*Q.qpack(K.transpose(1, 2), bits), bits).transpose(1, 2); v2 = Q.qunpack(*Q.qpack(V, bits), bits)
    chk[i] = dict(n=n, k_differ=int((k2 != fq_masked(K[None], bits, 32, -2, None)[0]).sum()), v_differ=int((v2 != fq_asym(V[None], bits, 32, -1)[0]).sum()),
                  words_per_32=int(Q.qpack(V[:, :32], bits)[0].shape[-1] * 32 // V.shape[-1]) if bits == 3 else bits)
res['storage_check'] = chk; print('[acc13] storage', chk, flush=True); del c1

# (a2) packed vs fake, B 1
sw.set('fake')
ref, ref_lg, res['runs']['ref'] = run(HP.EngineR(model, kvb=kvb, pace_on=pace_on), 1, keep=True)
sw.set('packed')
pk = Q.EnginePKQ(model, kvb=kvb, pace_on=pace_on, pace=pace)
pk1, pk1_lg, res['runs']['pk1'] = run(pk, 1, keep=True)
cmp = []
for k in range(8):
    x, y = ref[k], pk1[k]; m = min(len(x), len(y))
    fd = next((j for j in range(m) if x[j][1] != y[j][1]), None)
    upto = m if fd is None else fd + 1
    gaps = [float((ref_lg[k][j] - pk1_lg[k][j]).abs().max()) for j in range(upto)]
    cmp.append(dict(prompt=k, len=lens[k], steps=(len(x), len(y)), first_divergence=fd, max_gap_to_div=round(max(gaps), 4) if gaps else None,
                    mean_gap_to_div=round(sum(gaps) / len(gaps), 4) if gaps else None, argmax_agree=round(sum(x[j][1] == y[j][1] for j in range(m)) / m, 4),
                    gap_first8=[round(v, 4) for v in gaps[:8]], step0_gap=round(gaps[0], 4) if gaps else None,
                    ref_margin_at_div=round(x[fd][3], 4) if fd is not None else None, pk_margin_at_div=round(y[fd][3], 4) if fd is not None else None))
res['pk_vs_ref'] = cmp; del ref_lg, pk1_lg
print('[acc13] pk vs ref', [(c['first_divergence'], c['max_gap_to_div'], c['argmax_agree']) for c in cmp], flush=True)
outs = []
for k in range(8):
    tr, tp = [s[1] for s in ref[k]], [s[1] for s in pk1[k]]
    d = dict(prompt=k, len=lens[k], ref_tokens=tr, pk_tokens=tp, ref_margin=[round(s[3], 3) for s in ref[k]], pk_margin=[round(s[3], 3) for s in pk1[k]])
    if tok is not None:
        d['ref_text_head'] = tok.decode(tr[:200]); d['pk_text_head'] = tok.decode(tp[:200]); d['prompt_tail'] = tok.decode(tests[k][-60:])
    outs.append(d)
json.dump(outs, open(a.out.replace('.json', '') + '_outputs.json', 'w'))


def bitwise(base, r):
    per = []
    for k in range(8):
        x, y = base[k], r[k]; m = min(len(x), len(y))
        per.append(dict(prompt=k, steps=(len(x), len(y)), first_diff=next((j for j in range(m) if x[j][0] != y[j][0]), None)))
    return dict(bitwise=all(q['first_diff'] is None and q['steps'][0] == q['steps'][1] for q in per), per=per)


res['bitwise'] = {}
for B in [int(x) for x in a.bs.split(',') if x]:
    r, _, res['runs'][f'pk{B}'] = run(pk, B); res['bitwise'][B] = bitwise(pk1, r); print('[acc13] B', B, res['bitwise'][B]['bitwise'], flush=True)
res['graph'] = {}
if DEV == 'cuda':
    for B in [int(x) for x in a.graph_bs.split(',') if x]:
        pg = Q.EnginePKQ(model, kvb=kvb, pace_on=pace_on, graph=True, pace=pace)
        r, _, res['runs'][f'graph{B}'] = run(pg, B); res['graph'][B] = dict(info=dict(pg.graph_info), **bitwise(pk1, r))
        print('[acc13] graph B', B, res['graph'][B]['bitwise'], pg.graph_info, flush=True)
res['nan_steps'] = sum(s[2] for k in range(8) for s in pk1[k]); res['wall_total'] = time.time() - t00
if DEV == 'cuda': res['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
res['pass'] = dict(wcheck=wck['values_differ'] == 0, storage=all(v['k_differ'] == 0 and v['v_differ'] == 0 for v in chk.values()),
                   bitwise=all(v['bitwise'] for v in res['bitwise'].values()),
                   graph=all(v['bitwise'] and v['info']['failed'] is None for v in res['graph'].values()) if res['graph'] else None,
                   step0_gap_zero=all(c['step0_gap'] == 0 for c in cmp))
json.dump(res, open(a.out, 'w'), indent=1)
if a.tiny: os.remove(a.w4)
print('[acc13] done', res['pass'], flush=True)
