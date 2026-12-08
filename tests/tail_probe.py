"""12-01 TAIL-RISK ATTENTION DISTORTION (PROJECT.md 12-01; copy of aoe_probe.py + per-token tails). Per layer and tail token t: e_lt = |a_t - a_fp,t|^2 / |a_fp,t|^2;
stored per layer: mean, CVaR_0.95 and CVaR_0.99 over the 16 x 512 tokens; plus the cross-layer token tail (per token, mean over layers, then CVaR).
11-30 BLOCK-OUTPUT FIDELITY (AOE / MOE) -- a search score that is not a divergence of output distributions (PROJECT.md 11-30 14:0x).
Evidence it targets: both Qwen3 losses vs the knapsack (5.155, 5.762) are ATTENTION-SIDE under-spending at equal J (11-30 ksarch), and J
is a final-logit divergence on prose where MLP noise dominates. Reading: in J's own forward (16 gov_report docs, prefill into the quantized
cache, last 512 tokens in 128-token chunks), at every layer the attention block output (after o_proj) and the MLP block output of the
config vs the unquantized model through the same path, on the 512 tail tokens: rel error |a - a_fp|^2 / |a_fp|^2 per layer.
AOE = mean over layers of the attention rel error (PRIMARY); MOE the same for MLP; J of the same run stored beside it.
    python tests/aoe_probe.py --dirs ... --name Qwen3-8B --out save/aoe/Qwen3-8B_verdict.jsonl --all"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--all', action='store_true'); ap.add_argument('--N', type=int, default=64); ap.add_argument('--doc_tok', type=int, default=3000)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
from accelerate import Accelerator
import utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator(); UE.KEEP_LAST_PREFILL = True
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
# ---- 11-30 block-output hooks: capture attention / MLP outputs on the tail chunks of J's protocol ----
CAP = {'on': False, 'a': {}, 'm': {}}
def _hook(kind, l):
    def h(mod_, inp, out):
        if CAP['on']: CAP[kind].setdefault(l, []).append((out[0] if isinstance(out, tuple) else out)[0].detach().to(torch.bfloat16))
    return h
HOOKED = set()
def hook(mod):
    for name, sub in mod.named_modules():
        if id(sub) in HOOKED: continue
        p = name.split('.')
        if name.endswith('self_attn') and hasattr(sub, 'layer_idx'): sub.register_forward_hook(_hook('a', sub.layer_idx)); HOOKED.add(id(sub))
        elif name.endswith('.mlp') and p[-2].isdigit(): sub.register_forward_hook(_hook('m', int(p[-2]))); HOOKED.add(id(sub))
DOCS = []
for inp_, am_, _ in ev.train_loaders['chat:gov_report']:
    for i_ in range(inp_.shape[0]):
        assert bool(am_[i_].all()), 'padded document: the tail split below assumes none'; DOCS.append(inp_[i_])
print(f'[aoe] {len(DOCS)} J documents of {DOCS[0].shape[0]} tokens', flush=True)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)
@torch.no_grad()
def outs(arch):
    mod = ev.sample(arch); hook(mod); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
    A, M = {}, {}
    for d in DOCS:
        x = d.view(1, -1).cuda(); pre, tail = x[:, :-LT], x[:, -LT:]
        o = fwd(mod, pre, use_cache=True); pkv = o.past_key_values; CAP['on'] = True; CAP['a'] = {}; CAP['m'] = {}
        for c in range(0, LT, 128): o = fwd(mod, tail[:, c:c + 128], past_key_values=pkv, use_cache=True); pkv = o.past_key_values
        CAP['on'] = False
        for l in CAP['a']: A.setdefault(l, []).append(torch.cat(CAP['a'][l], 0))
        for l in CAP['m']: M.setdefault(l, []).append(torch.cat(CAP['m'][l], 0))
        del o, pkv
    return {l: torch.stack(A[l]) for l in A}, {l: torch.stack(M[l]) for l in M}, float(list(v.values())[0])
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
if 'Qwen3' not in m:
    x = json.loads(next(csv.DictReader(open(a.dirs[0] + '/archs.csv')))['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
TA, TM, JT = outs(fa); print(f'[aoe] teacher {len(TA)} attn / {len(TM)} mlp layers, tail {tuple(TA[0].shape)}, J(FP16 path) {JT:.5f}', flush=True)
json.dump({'attn': [float((TA[l].float() ** 2).sum()) for l in sorted(TA)], 'mlp': [float((TM[l].float() ** 2).sum()) for l in sorted(TM)]}, open(a.out + '.teacher.json', 'w')) if os.path.dirname(a.out) and os.makedirs(os.path.dirname(a.out), exist_ok=True) is None else None   # 11-30: teacher block-output energies (absolute error = rel x these)
rel = lambda S, T: [float(((S[l].float() - T[l].float()) ** 2).sum() / (T[l].float() ** 2).sum()) for l in sorted(T)]
def tok(S, T): return torch.stack([((S[l].float() - T[l].float()) ** 2).sum(-1) / (T[l].float() ** 2).sum(-1).clamp_min(1e-12) for l in sorted(T)]).reshape(len(T), -1)
def cvar(x, q): k = max(1, int(round((1 - q) * x.shape[-1]))); return x.topk(k, -1).values.mean(-1)
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); SA, SM, J = outs(json.loads(r['arch_json'])); ra, rm = rel(SA, TA), rel(SM, TM)
        E = tok(SA, TA); X = E.mean(0)
        row = dict(dir=d, idx=r['idx'], J=J, attn=ra, mlp=rm, AOE=float(np.mean(ra)), MOE=float(np.mean(rm)), tmean=E.mean(-1).tolist(), cv95=cvar(E, 0.95).tolist(), cv99=cvar(E, 0.99).tolist(),
                   TAIL95=float(cvar(E, 0.95).mean()), TAIL99=float(cvar(E, 0.99).mean()), XT95=float(cvar(X, 0.95)), XT99=float(cvar(X, 0.99)), XMEAN=float(X.mean()), sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush(); del SA, SM
        if n_ < 3 or n_ % 10 == 0: print(f'[tail] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} AOE {row["AOE"]:.5f} TAIL95 {row["TAIL95"]:.5f} XT99 {row["XT99"]:.5f} {row["sec"]} s', flush=True)
print('[aoe] done', flush=True)
