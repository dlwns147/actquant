"""11-27 PRISM-TYPE FEATURE GEOMETRY as a search metric (related-work baseline: Lin & Sun, arXiv 2605.11608, Theorem 1 with W = I and the
unquantized lm_head, so the head term is 0 and the bound is K_feat * delta, delta^2 = (rho_T - rho_P)^2 + 2 rho_T rho_P (1 - Omega)).
Z = output of the final norm (the features the lm_head reads) at the 512 scored positions of the 16 stage-2 gov documents, same
prefill + stride-128 path and quantized cache as J; T = the unquantized model through the same path. Per config: rho_P, Omega (trace
Procrustes similarity), scale term, shape term, delta, and J of the same pass.
    python tests/prism_probe.py --dirs ... --name Qwen3-8B --out save/prism/Qwen3-8B.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--all', action='store_true')
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
from accelerate import Accelerator
import utils.eval as UE
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator(); UE.KEEP_LAST_PREFILL = True
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
BUF = []
def hook(mod_, inp, out):
    if out.shape[1] <= 128: BUF.append(out.detach().float().reshape(-1, out.shape[-1]))   # stride chunks only (the scored window), not the prefill
def feats(arch):
    mod = ev.sample(arch); h = mod.model.norm.register_forward_hook(hook); BUF.clear()
    v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last'); h.remove()
    Z = torch.cat(BUF, 0); BUF.clear(); return Z, float(list(v.values())[0])
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
fa = json.loads(fp)
if 'Qwen3' not in m:                                       # same all-16-bit config shape for the other models: every linear / K / V at 16, no pruning
    any_r = next(csv.DictReader(open(a.dirs[0] + '/archs.csv'))); x = json.loads(any_r['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
ZT, JT = feats(fa); n = ZT.shape[0]; rT = float(ZT.norm() / n ** 0.5); nd = n // len(a.doc_ids)
print(f'[prism] {m}: teacher features {tuple(ZT.shape)}, rho_T {rT:.3f}, J(FP16 path) {JT:.5f}', flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = []
for d in a.dirs:
    for r in csv.DictReader(open(d + '/archs.csv')):
        e = [f'{d}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl', f'{d}/m_rot_s1/result_{r["idx"]}.json']
        if (a.all or (any(os.path.exists(x) for x in e) and not (r.get('who') or '').startswith(('knap', 'grid')))) and (d, r['idx']) not in done: todo.append((d, r))
todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); ZP, J = feats(json.loads(r['arch_json']))
        assert ZP.shape == ZT.shape, (ZP.shape, ZT.shape)
        rP = float(ZP.norm() / n ** 0.5); Om = float((ZT * ZP).sum() / (ZT.norm() * ZP.norm()))
        per = [(float(ZT[i * nd:(i + 1) * nd].norm() / nd ** 0.5), float(ZP[i * nd:(i + 1) * nd].norm() / nd ** 0.5),
                float((ZT[i * nd:(i + 1) * nd] * ZP[i * nd:(i + 1) * nd]).sum() / (ZT[i * nd:(i + 1) * nd].norm() * ZP[i * nd:(i + 1) * nd].norm()))) for i in range(len(a.doc_ids))]
        row = dict(dir=d, idx=r['idx'], J=J, rho_T=rT, rho_P=rP, Omega=Om, scale=(rT - rP) ** 2, shape=2 * rT * rP * (1 - Om), delta=((rT - rP) ** 2 + 2 * rT * rP * (1 - Om)) ** 0.5,
                   per_doc=per, sec=round(time.time() - t0, 1))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if n_ < 3 or n_ % 10 == 0: print(f'[prism] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} rho_P {rP:.3f} Omega {Om:.5f} scale {row["scale"]:.4g} shape {row["shape"]:.4g} {row["sec"]} s', flush=True)
print('[prism] done', flush=True)
