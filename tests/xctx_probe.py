"""12-02 R6 CROSSED-CONTEXT ASSIGNMENT METRIC M (Codex R6 proposal 1; registered in PROJECT.md). For each frozen pair of gov_report TRAIN
documents (save/xctx/pairs.json from tests/xctx_pairs.py; no verdict data), prefill the distant prefix P_i into the QUANTIZED cache (real path),
then score the 32-token span y_j after the local lead-in u_j: l_ij = log p_c(y_j | P_i, u_j). D = l11 + l22 - l12 - l21 (assignment
log-likelihood ratio; anything that depends only on u_j, y_j cancels). M = P(D > 0) + 0.5 P(D = 0). No FP16 reference enters M.
Also stored: per-token span log-probs and top-1 hits (own-context span lp = the cheap control).
    python tests/xctx_probe.py --rows_file save/rule/panel_rows.json --part 0/2 --out save/xctx/Qwen3-8B_M.jsonl"""
import argparse, csv, hashlib, json, os, random, sys, time
from types import SimpleNamespace
import copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', default=None); ap.add_argument('--rows_file', default=None); ap.add_argument('--part', default='0/1'); ap.add_argument('--out', required=True)
a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
import utils.helmet as UH
from transformers import AutoTokenizer
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; L = 16384
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
tok = AutoTokenizer.from_pretrained(f'{pth}/{m}', use_fast=True)
D_ = {'s0le': f'save/awq_table/2611231600_{m}_{T_}_s0le', 'finals': f'save/awq_table/2611101700_{m}_{T_}_finals'}
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
def arch_of(t):
    if t == 'fp16': return json.loads(fpr)
    if t.startswith('path='):
        d, i = t[5:].rsplit('#', 1); return json.loads(next(r for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] == i)['arch_json'])
    w, i = t.split(':'); return json.loads(next(r for r in csv.DictReader(open(D_[w] + '/archs.csv')) if r['idx'] == i)['arch_json'])
tags = (['fp16'] + [f'path={d}#{i}' for d, i, _ in json.load(open(a.rows_file))]) if a.rows_file else a.rows.split(',')
k, n = map(int, a.part.split('/')); tags = tags[k::n]
PAIRS = json.load(open('save/xctx/pairs.json'))
done = {json.loads(x)['tag'] for x in open(a.out)} if os.path.exists(a.out) else set()
def prefill(mod, P):
    x = torch.tensor([P], device='cuda')
    try: return mod(x, use_cache=True, logits_to_keep=1).past_key_values
    except TypeError: return mod(x, use_cache=True, num_logits_to_keep=1).past_key_values
def span_lp(mod, pkv, u, y):
    x = torch.tensor([u + y], device='cuda')
    try: lg = mod(x, past_key_values=pkv, use_cache=True, logits_to_keep=x.shape[1]).logits[0].float()
    except TypeError: lg = mod(x, past_key_values=pkv, use_cache=True, num_logits_to_keep=x.shape[1]).logits[0].float()
    lp = torch.log_softmax(lg[len(u) - 1:len(u) - 1 + len(y)], -1); g = torch.tensor(y, device='cuda')
    tl = lp.gather(1, g[:, None])[:, 0]
    top = lg[len(u) - 1:len(u) - 1 + len(y)].argmax(-1)
    return tl.tolist(), (top == g).float().tolist()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'a') as fo, torch.no_grad():
    for tag in tags:
        if tag in done: continue
        t0 = time.time(); mod = ev.sample(arch_of(tag)); recs = []
        for pi, pr in enumerate(PAIRS):
            L = [[None, None], [None, None]]; T = [[None, None], [None, None]]; A1 = [[None, None], [None, None]]
            for i in (0, 1):
                pkv = prefill(mod, pr['docs'][i]['P'])
                for j in (0, 1):
                    pk = copy.deepcopy(pkv) if j == 0 else pkv
                    tl, ac = span_lp(mod, pk, pr['docs'][j]['u'], pr['docs'][j]['y']); L[i][j] = float(sum(tl)); T[i][j] = tl; A1[i][j] = ac
                del pkv
            D = L[0][0] + L[1][1] - L[0][1] - L[1][0]
            recs.append(dict(p=pi, Lp=pr['Lp'], L=L, D=D, tok=T, top1=A1))
        M = float(np.mean([(r['D'] > 0) + 0.5 * (r['D'] == 0) for r in recs]))
        row = dict(tag=tag, M=M, Dmean=float(np.mean([r['D'] for r in recs])), own=float(np.mean([r['L'][0][0] + r['L'][1][1] for r in recs]) / 2), recs=recs)
        fo.write(json.dumps(row) + '\n'); fo.flush()
        print(f'[xctx] {tag}: M {M:.3f} Dmean {row["Dmean"]:+.3f} own span lp {row["own"]:.2f} ({time.time() - t0:.0f} s)', flush=True)
print('[xctx] done', flush=True)
