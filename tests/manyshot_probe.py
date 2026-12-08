"""11-30 MANY-SHOT AGGREGATION x KV QUANTIZATION PROBE (research idea 2, PROJECT.md 11-30 21:4x). Synthetic, benchmark-free task: 32 random keys
(code-like strings), each with a true label in 0-9; demo lines 'key = label' (label = one digit token) where the label is the true one with prob 0.6 and uniform otherwise,
so the answer needs AGGREGATION over all of a key's demos (the many-shot mechanism: more shots = more evidence). Context lengths 1K-16K
(more demos per key); then 32 teacher-forced query lines (each key once) at the end. Per query: correct iff the true label is the argmax over the
10 label tokens; margin = logit(true) - max logit(other labels). Real config path (single-shot fake quant, last 128 FP).
    python tests/manyshot_probe.py --out save/manyshot/Qwen3-8B.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True); ap.add_argument('--n_ctx', type=int, default=8)
ap.add_argument('--rows', default='fp16,s0le:0,knap:0,s0le:3,knap:3,s0le:6,knap:6'); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = a.name; Q = 'Qwen3' in m; pth = '/SSD/huggingface/' + ('Qwen' if Q else 'meta-llama'); T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; LS = (1024, 2048, 4096, 8192, 16384)
config = json.load(open('config/qwen3.json' if Q else 'config/llama.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); E = lambda s: tok(s, add_special_tokens=False)['input_ids']
LAB = [E(f'{d}') for d in range(10)]; assert all(len(x) == 1 for x in LAB), LAB; LAB = [x[0] for x in LAB]
rng = np.random.default_rng(0); AL = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
def make(L, seed):
    r = np.random.default_rng(seed); keys = ['-'.join(''.join(r.choice(list(AL), 3)) for _ in range(2)) for _ in range(32)]; true = r.integers(0, 10, 32)
    head = E('Each line maps a code to a digit. Lines can be noisy; the right digit for a code is the one it gets most often.\n'); ids = list(head)
    qs = []; 
    for i in r.permutation(32): qs.append((E(f'{keys[i]} = '), int(true[i])))
    qlen = sum(len(q) + 2 for q, _ in qs)
    while True:
        i = int(r.integers(0, 32)); lab = int(true[i]) if r.random() < 0.6 else int(r.integers(0, 10)); line = E(f'{keys[i]} = ') + [LAB[lab]] + E('\n')
        if len(ids) + len(line) + qlen + 8 > L: break
        ids += line
    ids += E('\n'); pos = []
    for q, t in qs:
        ids += q; pos.append((len(ids) - 1, t)); ids += [LAB[t]] + E('\n')
    return ids, pos
CTX = {L: [make(L, 1000 * L + s) for s in range(a.n_ctx)] for L in LS}
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv')))
kn = list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T_}_finals/archs.csv' if Q else f'save/awq_table/2610150100_{m}_{T_}_mckpfp16keep/archs.csv')))
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json'] if Q else None
def arch_of(tag):
    if tag == 'fp16': return json.loads(fpr)
    w, b = tag.split(':'); b = int(b)
    return json.loads(src[b]['arch_json']) if w == 's0le' else json.loads(kn[2 * b + 1 if Q else b]['arch_json'])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'a') as fo, torch.no_grad():
    for tag in a.rows.split(','):
        t0 = time.time(); mod = ev.sample(arch_of(tag)); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
        for L in LS:
            acc_, mar = [], []
            for ids, pos in CTX[L]:
                keep = len(ids) - pos[0][0] + 1
                try: o = mod(torch.tensor([ids], device='cuda'), use_cache=False, logits_to_keep=keep)
                except TypeError: o = mod(torch.tensor([ids], device='cuda'), use_cache=False, num_logits_to_keep=keep)
                lg = o.logits[0].float(); off = len(ids) - lg.shape[0]
                for p, t in pos:
                    z = lg[p - off, LAB]; acc_.append(int(z.argmax()) == t); zo = z.clone(); zo[t] = -1e9; mar.append(float(z[t] - zo.max()))
                del o
            row = dict(model=m, tag=tag, budget=None if tag == 'fp16' else src[int(tag.split(':')[1])]['budget'], L=L, acc=float(np.mean(acc_)), margin=float(np.mean(mar)), n=len(acc_))
            fo.write(json.dumps(row) + '\n'); fo.flush(); print(f'[ms] {tag:8s} L {L:5d}: acc {row["acc"]:.3f} margin {row["margin"]:+.2f} ({time.time() - t0:.0f} s)', flush=True)
        del mod; torch.cuda.empty_cache()
print('[ms] done', flush=True)
