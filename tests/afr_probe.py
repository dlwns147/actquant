"""11-30 ATTENTION-ROUTING FIDELITY (AFR) -- a search score that is not a divergence of output distributions (PROJECT.md 11-30 18:0x).
Theory (extreme values, tests/evt_flip_probe.py 17:4x read): a query's top-1 key flips when quantization noise on L competing logits
beats the FP margin; the competing maximum grows like sigma sqrt(2 ln L), so retrieval-type failures are governed by the top-1 FLIP RATE,
not by mean error energy. AFR_L = mean over layers of the top-1 key flip rate of the config's own queries (FP keys vs the config's
quantised + pruned keys), last 512 queries of 8 sequences of concatenated gov_report TEST documents (seed 0) at length L; real config path
(single-shot fake quant, last 128 FP). L = 4096 and 16384 per config.
    python tests/afr_probe.py --dirs ... --name Qwen3-8B --out save/afr/Qwen3-8B_verdict.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True); ap.add_argument('--dirs', nargs='+', required=True)
ap.add_argument('--n_seq', type=int, default=8); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
m = a.name; Q = 'Qwen3' in m; pth = '/SSD/huggingface/' + ('Qwen' if Q else 'meta-llama'); LS = (4096, 16384); TL = 512
if Q: import model.qwen3_kivi as MK
else: import model.llama_kivi as MK
config = json.load(open('config/qwen3.json' if Q else 'config/llama.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); SEQ, cur = [], []
bos = [] if Q or tok.bos_token_id is None else [tok.bos_token_id]; cur = list(bos)
for x in G:
    cur += tok(x['document'], add_special_tokens=False)['input_ids'] + tok('\n\n', add_special_tokens=False)['input_ids']
    if len(cur) >= LS[-1]: SEQ.append(cur[:LS[-1]]); cur = list(bos)
    if len(SEQ) >= a.n_seq: break
_orig = MK.quant_kv_output; ACC = {}
def probe(module, k, v, mask, query_states=None):
    kr, vr = _orig(module, k, v, mask, query_states=query_states)
    l = module.layer_idx; cfg = module.config.kivi_config; Tk = k.shape[2]; saved = (cfg.k_bits[l], cfg.k_pruning_dim[l])
    try:
        cfg.k_bits[l] = 16; cfg.k_pruning_dim[l] = 0; kf, _ = _orig(module, k, v, mask, query_states=query_states)
    finally:
        cfg.k_bits[l], cfg.k_pruning_dim[l] = saved
    q = query_states[:, :, -TL:].float(); rep = q.shape[1] // k.shape[1]; causal = torch.arange(Tk, device=q.device)[None, :] > torch.arange(Tk - TL, Tk, device=q.device)[:, None]
    sf = ((q @ kf.float().repeat_interleave(rep, 1).transpose(-1, -2)) * module.scaling).masked_fill(causal, float('-inf'))
    sq = ((q @ kr.float().repeat_interleave(rep, 1).transpose(-1, -2)) * module.scaling).masked_fill(causal, float('-inf'))
    ACC.setdefault(l, []).append((sq.argmax(-1) != sf.argmax(-1)).float().mean().item()); del sf, sq
    return kr, vr
MK.quant_kv_output = probe
def fwd(mod, x):
    try: return mod(x, use_cache=False, logits_to_keep=1)
    except TypeError: return mod(x, use_cache=False, num_logits_to_keep=1)
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(l)['dir'], json.loads(l)['idx']) for l in open(a.out)} if os.path.exists(a.out) else set()
todo = [(d, r) for d in a.dirs for r in csv.DictReader(open(d + '/archs.csv')) if (d, r['idx']) not in done]; todo = todo[:a.limit] if a.limit else todo
print(f'[afr] {m}: {len(SEQ)} sequences of {LS[-1]} tokens; {len(todo)} configs to measure', flush=True)
with open(a.out, 'a') as fo:
    for n_, (d, r) in enumerate(todo):
        t0 = time.time(); mod = ev.sample(json.loads(r['arch_json'])); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False; row = dict(dir=d, idx=r['idx'])
        for L in LS:
            ACC.clear()
            with torch.no_grad():
                for s_ in SEQ: fwd(mod, torch.tensor([s_[:L]], device='cuda'))
            fl = [float(np.mean(ACC[l])) for l in sorted(ACC)]; row[f'flip{L}'] = fl; row[f'AFR{L}'] = float(np.mean(fl))
        row['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(row) + '\n'); fo.flush(); torch.cuda.empty_cache()
        if n_ < 3 or n_ % 10 == 0: print(f'[afr] {n_ + 1}/{len(todo)} {r["idx"]}: AFR4096 {row["AFR4096"]:.4f} AFR16384 {row["AFR16384"]:.4f} {row["sec"]} s', flush=True)
print('[afr] done', flush=True)
