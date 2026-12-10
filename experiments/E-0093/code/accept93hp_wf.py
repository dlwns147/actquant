"""[accept93hp_wf = accept93hp with W4 NOT swapped to E-0080 PackedLinear: both engines use E-0090's fake W4 ($QW, E-0086 AWQ-only),
 so packed-vs-fake isolates the KV storage / kernels. E-0080's w4packed is the E-0068 AWQ+GPTQ set, a different W4 (call 5).]
E-0093 step 8 acceptance for engine93hp (hyb93hp.EnginePK) against the rotated fake reference (hyb93hp.EngineR).
 arms: kv2p = W4 + KIVI2 (Hadamard) + PACE48 state;  kv4 = W4 + KIVI4 (Hadamard) + fp32 state.  --tiny: random 4-layer model, no W4.
 1. ref  = EngineR B=1 greedy (fake W4 = dequantised BF16 weights) -> tokens, logits (kept on device)
 2. pk1  = EnginePK B=1 greedy (W4 = E-0080 PackedLinear)          -> vs ref: max |logit gap| before the first token divergence,
                                                                      argmax agreement, first divergence step
 3. pkB  = EnginePK B = 8 / 24 (fillers refilled)                   -> bitwise vs pk1 (sha of every fp32 logits row)
 4. pkG  = EnginePK B = 8 with the CUDA-graph decode step            -> bitwise vs pk1 (+ capture status)
 + storage check: unpack(quant_pack(x)) == e61 fq_asym / fq_masked on rotated K / V (bitwise)."""
import argparse, hashlib, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--tiny', action='store_true'); p.add_argument('--arm', default='kv2p', choices=['kv2p', 'kv4'])
p.add_argument('--n', type=int, default=1024); p.add_argument('--bs', default='8,24'); p.add_argument('--graph_bs', type=int, default=8)
p.add_argument('--out', required=True); p.add_argument('--device', default='cuda'); a = p.parse_args()
import arms as A, arms68 as R
import hyb93b as H, hyb93hp as HP
DEV = a.device; torch.manual_seed(0); t00 = time.time(); bits = 2 if a.arm == 'kv2p' else 4; pace_on = a.arm == 'kv2p'
if a.tiny:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    c = json.load(open('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B/config.json'))['text_config']
    c.update(num_hidden_layers=4, layer_types=c['layer_types'][:4], vocab_size=2048, mtp_num_hidden_layers=0); c.pop('model_type', None)
    c.update(hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=4,
             linear_num_value_heads=8, linear_key_head_dim=32, linear_value_head_dim=32)
    cfg = Qwen3_5TextConfig(**c); cfg._attn_implementation = 'sdpa'
    model = Qwen3_5ForCausalLM(cfg).to(DEV, torch.bfloat16).eval()
    g = torch.Generator().manual_seed(1); lens = [5, 21, 33, 40, 64, 70, 97, 130]
    tests = [torch.randint(10, 2048, (L,), generator=g).tolist() for L in lens]
    fill = [torch.randint(10, 2048, (int(torch.randint(3, 60, (1,), generator=g)),), generator=g).tolist() for _ in range(60)]
    pace = A.pace48_int8buf(model, torch.randint(10, 2048, (2, 256), generator=g).to(DEV))[0] if pace_on else None
else:
    model, tok = R.load_model(os.environ['M4B']); R.set_weights(model, 'awqgptq4')
    pace = R.calibrate_pace(model, tok)[0] if pace_on else None
    its = json.load(open(os.environ['E90'] + '/results/items/items.json'))
    enc = lambda x: tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True)  # noqa: E731
    allp = [tok(enc(x))['input_ids'] for x in its[:200]]
    order = sorted(range(len(allp)), key=lambda i: len(allp[i])); pick = [order[int(q * (len(order) - 1))] for q in (0, .14, .28, .42, .57, .71, .85, 1)]
    tests = [allp[i] for i in pick]; lens = [len(x) for x in tests]; fill = [allp[i] for i in range(len(allp)) if i not in pick]
for q in model.parameters(): q.requires_grad_(False)
rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
att = H.Engine(model).att; kvb = {i: bits for i in att}
Tmax = ((max(lens) + a.n + 64 + 511) // 512) * 512
res = dict(arm=a.arm, tiny=a.tiny, device=DEV, lens=lens, n=a.n, mf=H.MF, Tmax=Tmax, runs={})
gf = torch.Generator().manual_seed(7)


def sig(lg):
    x = lg.detach().float().cpu().contiguous()
    return hashlib.sha1(x.numpy().tobytes()).hexdigest()[:16], int(torch.argmax(x)), bool(torch.isnan(x).any())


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
    print(f'[acc8] {type(eng).__name__} B={B} wall {time.time() - t0:.0f}s calls {st["calls"]}', flush=True)
    return rec, lg_keep, dict(wall=time.time() - t0, calls=st['calls'])


# storage identity (rotated values from a real prefill of test prompt 7)
from e61 import fq_asym, fq_masked
with torch.no_grad(), rt.context():
    c1, _ = HP.EngineR(model, kvb=kvb, pace_on=False).prefill(tests[7])
P = HP.p80(); chk = {}
for i in att[:2]:
    K = HP.rot(c1.layers[i].keys[0]); V = HP.rot(c1.layers[i].values[0]); n = K.shape[1] // 32 * 32; K, V = K[:, :n], V[:, :n]
    k2 = P['unpack'](*P['quant_pack'](K.transpose(1, 2), bits), bits).transpose(1, 2); v2 = P['unpack'](*P['quant_pack'](V, bits), bits)
    chk[i] = dict(n=n, k_differ=int((k2 != fq_masked(K[None], bits, 32, -2, None)[0]).sum()), v_differ=int((v2 != fq_asym(V[None], bits, 32, -1)[0]).sum()))
res['storage_check'] = chk; print('[acc8] storage', chk, flush=True); del c1

ref, ref_lg, res['runs']['ref'] = run(HP.EngineR(model, kvb=kvb, pace_on=pace_on), 1, keep=True)
res['w4_packed'] = 0   # fake W4 kept (see header)
pk = HP.EnginePK(model, kvb=kvb, pace_on=pace_on)
pk1, pk1_lg, res['runs']['pk1'] = run(pk, 1, keep=True)
cmp = []
for k in range(8):
    x, y = ref[k], pk1[k]; m = min(len(x), len(y))
    fd = next((j for j in range(m) if x[j][1] != y[j][1]), None)
    upto = m if fd is None else fd + 1
    gaps = [float((ref_lg[k][j] - pk1_lg[k][j]).abs().max()) for j in range(upto)]
    cmp.append(dict(prompt=k, len=lens[k], steps=(len(x), len(y)), first_divergence=fd, max_gap_to_div=round(max(gaps), 4) if gaps else None,
                    mean_gap_to_div=round(sum(gaps) / len(gaps), 4) if gaps else None, argmax_agree=round(sum(x[j][1] == y[j][1] for j in range(m)) / m, 4),
                    gap_first8=[round(v, 4) for v in gaps[:8]]))
res['pk_vs_ref'] = cmp; del ref_lg, pk1_lg
print('[acc8] pk vs ref', [(c['first_divergence'], c['max_gap_to_div']) for c in cmp], flush=True)


def bitwise(base, r):
    per = []
    for k in range(8):
        x, y = base[k], r[k]; m = min(len(x), len(y))
        per.append(dict(prompt=k, steps=(len(x), len(y)), first_diff=next((j for j in range(m) if x[j][0] != y[j][0]), None)))
    return dict(bitwise=all(q['first_diff'] is None and q['steps'][0] == q['steps'][1] for q in per), per=per)


res['bitwise'] = {}
for B in [int(x) for x in a.bs.split(',') if x]:
    r, _, res['runs'][f'pk{B}'] = run(pk, B); res['bitwise'][B] = bitwise(pk1, r); print('[acc8] B', B, res['bitwise'][B]['bitwise'], flush=True)
if DEV == 'cuda' and a.graph_bs:
    pg = HP.EnginePK(model, kvb=kvb, pace_on=pace_on, graph=True)
    r, _, res['runs']['graph'] = run(pg, a.graph_bs); res['graph'] = dict(info=pg.graph_info, **bitwise(pk1, r))
    print('[acc8] graph', res['graph']['bitwise'], pg.graph_info, flush=True)
res['nan_steps'] = sum(s[2] for k in range(8) for s in pk1[k]); res['wall_total'] = time.time() - t00
if DEV == 'cuda': res['peak_gib'] = torch.cuda.max_memory_allocated() / 2**30
json.dump(res, open(a.out, 'w'))
print('[acc8] done', {B: v['bitwise'] for B, v in res['bitwise'].items()}, 'graph', res.get('graph', {}).get('bitwise'), flush=True)
