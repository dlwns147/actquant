"""11-30 COUNTERFACTUAL-RESPONSE FIDELITY (CRF) -- registered in PROJECT.md 11-30 00:40. Not a distance to FP16 at one input: how the output
CHANGES when the context is edited, compared with how FP16's output changes. N gov_report TEST documents (seed 0, no benchmark data): context C =
first --ctx tokens, scored tail T = next --tail tokens; C' = C with one --span-token span (random position in its first --edit_max tokens) replaced
by a span of another test document. Both contexts are prefilled into the quantized cache and T is fed in 128-token chunks (stage-2 stride).
delta(t) = log p(T_t | C', T_<t) - log p(T_t | C, T_<t) per tail token; CRF = 1 - Pearson(delta_cfg, delta_FP) over all tokens (lower = better).
Per-token deltas of every config go to <out dir>/crf_tok/<m>/<dir tag>_<idx>.npz for token-level analysis; J of the same run is stored.
    python tests/crf_probe.py --dirs ... --name Qwen3-8B --out save/crf/Qwen3-8B_mad.jsonl --all"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--all', action='store_true'); ap.add_argument('--N', type=int, default=64); ap.add_argument('--doc_tok', type=int, default=3000)
ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a, _unk = ap.parse_known_args()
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

ap2 = argparse.ArgumentParser(add_help=False); ap2.add_argument('--ctx', type=int, default=2560); ap2.add_argument('--tail', type=int, default=256)
ap2.add_argument('--span', type=int, default=256); ap2.add_argument('--edit_max', type=int, default=2048); b_, _ = ap2.parse_known_args()
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); rng = np.random.default_rng(0); need = b_.ctx + b_.tail
G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= need: DOCS.append(ids[:need])
    if len(DOCS) >= a.N: break
bos = [tok.bos_token_id] if tok.bos_token_id is not None and 'Llama' in m else []
PAIRS = []
for i, d in enumerate(DOCS):
    o = DOCS[(i + 1) % len(DOCS)]; s = int(rng.integers(0, b_.edit_max - b_.span)); s2 = int(rng.integers(0, b_.ctx - b_.span))
    C = bos + d[:b_.ctx]; Ce = bos + d[:s] + o[s2:s2 + b_.span] + d[s + b_.span:b_.ctx]; T = d[b_.ctx:need]; PAIRS.append((C, Ce, T))
print(f'[crf] {m}: {len(PAIRS)} documents, context {b_.ctx}, edit span {b_.span} in the first {b_.edit_max}, tail {b_.tail}', flush=True)
@torch.no_grad()
def tail_lp(mod, C, T):
    x = torch.tensor([C], device='cuda')
    try: o = mod(x, use_cache=True, logits_to_keep=1)
    except TypeError: o = mod(x, use_cache=True, num_logits_to_keep=1)
    L = [o.logits[0, -1:].float().log_softmax(-1)]; pkv = o.past_key_values
    for c in range(0, len(T) - 1, 128):
        y = torch.tensor([T[c:min(c + 128, len(T) - 1)]], device='cuda'); o = mod(y, past_key_values=pkv, use_cache=True); pkv = o.past_key_values
        L.append(o.logits[0].float().log_softmax(-1))
    L = torch.cat(L, 0); del o, pkv
    return L.gather(1, torch.tensor(T, device='cuda')[:, None])[:, 0].cpu().numpy()      # log p of each gold tail token
@torch.no_grad()
def deltas(arch):
    mod = ev.sample(arch); v, _ = ev.eval(acc, arch, 'loss', model=mod, loss_func='jsd', stride=128, prefill_prompt=True, last_tokens=LT, score='last')
    base = np.stack([tail_lp(mod, C, T) for C, _, T in PAIRS]); edit = np.stack([tail_lp(mod, Ce, T) for _, Ce, T in PAIRS])
    return edit - base, base, float(list(v.values())[0])
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']; fa = json.loads(fp)
if 'Qwen3' not in m:
    x = json.loads(next(csv.DictReader(open(a.dirs[0] + '/archs.csv')))['arch_json'])
    for k in x['q']['w']: x['q']['w'][k] = [16] * len(x['q']['w'][k])
    x['q']['k'] = [[16, 128]] * len(x['q']['k']); x['q']['v'] = [[16, 128]] * len(x['q']['v']); x['p'] = {'k': [0] * len(x['p']['k']), 'v': [0] * len(x['p']['v'])}; fa = x
os.makedirs(os.path.dirname(a.out), exist_ok=True)
DT, BT, JT = deltas(fa); print(f'[crf] teacher: mean |delta| {np.abs(DT).mean():.4f}, mean tail log p {BT.mean():.3f}, J(FP16 path) {JT:.5f}', flush=True)
od = os.path.join(os.path.dirname(a.out), 'crf_tok', m); os.makedirs(od, exist_ok=True); np.savez(f'{od}/teacher.npz', delta=DT.astype(np.float32), base=BT.astype(np.float32))
done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); D, B, J = deltas(json.loads(r['arch_json']))
        pd_ = [float(np.corrcoef(D[i], DT[i])[0, 1]) for i in range(len(D))]
        row = dict(dir=d, idx=r['idx'], J=J, CRF=float(1 - np.corrcoef(D.ravel(), DT.ravel())[0, 1]), doc_corr=pd_, gain=float(np.polyfit(DT.ravel(), D.ravel(), 1)[0]),
                   mean_abs_delta=float(np.abs(D).mean()), base_gap=float((BT - B).mean()), sec=round(time.time() - t0, 1))
        np.savez(f'{od}/{os.path.basename(d)}_{r["idx"]}.npz', delta=D.astype(np.float32), base=B.astype(np.float32))
        fo.write(json.dumps(row) + '\n'); fo.flush()
        if n_ < 3 or n_ % 10 == 0: print(f'[crf] {n_ + 1}/{len(todo)} {r["idx"]}: J {J:.4f} CRF {row["CRF"]:.4f} gain {row["gain"]:.3f} |delta| {row["mean_abs_delta"]:.4f} {row["sec"]} s', flush=True)
print('[crf] done', flush=True)
