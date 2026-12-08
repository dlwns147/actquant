"""11-30 EXTREME-VALUE (EVT) RETRIEVAL-MARGIN PROBE (PROJECT.md 11-30 17:4x). Theory: an attention query retrieves key j* when
q.k_j* exceeds max_{j != j*} q.k_j; with quantization noise e_j on every logit, the top-1 target flips when the FP margin
m = s_(1) - s_(2) is exceeded by noise, and the competing maximum over L keys grows like sigma sqrt(2 ln L) (Gumbel), so the flip rate
rises with ln L at fixed bits while the MEAN attention-output error stays flat (11-30 13:36). Measure on 8 sequences of concatenated
gov_report TEST documents (16384 tokens, seed 0), nested prefixes L = 4096 / 8192 / 16384, last 512 queries of each prefix, real
config path (W, KV bits, ThinK, rotation; single-shot fake quant, last 128 FP): per layer the top-1 key flip rate of the config's own
queries against FP keys vs quantised keys, the FP margin and the max logit perturbation. Configs: Qwen3 s0le and knapsack at 5.155 / 5.762."""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True); ap.add_argument('--n_seq', type=int, default=8); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
import model.qwen3_kivi as MK
m = a.name; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; LS = (4096, 8192, 16384); TL = 512
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); SEQ, cur = [], []
for x in G:
    cur += tok(x['document'], add_special_tokens=False)['input_ids'] + tok('\n\n', add_special_tokens=False)['input_ids']
    if len(cur) >= LS[-1]: SEQ.append(cur[:LS[-1]]); cur = []
    if len(SEQ) >= a.n_seq: break
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv'))); kn = list(csv.DictReader(open(f'save/awq_table/2611101700_{m}_{T_}_finals/archs.csv')))
CFG = {f'{w}_{src[b]["budget"]}': json.loads((src[b] if w == 'ours' else kn[2 * b + 1])['arch_json']) for b in (3, 6) for w in ('ours', 'knap')}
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
    top2 = sf.topk(2, -1); flip = (sq.argmax(-1) != top2.indices[..., 0]).float().mean().item(); marg = (top2.values[..., 0] - top2.values[..., 1]).median().item()
    pert = (sq - sf).nan_to_num(0, 0, 0).abs().amax(-1).median().item(); mass = sf.softmax(-1).gather(-1, top2.indices[..., :1]).median().item()
    r = ACC.setdefault(l, np.zeros(5)); r += np.array([flip, marg, pert, mass, 1.0])
    return kr, vr
MK.quant_kv_output = probe; OUT = {}
for name, arch in CFG.items():
    mod = ev.sample(arch); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
    for L in LS:
        ACC.clear(); t0 = time.time()
        with torch.no_grad():
            for sq_ in SEQ: mod(torch.tensor([sq_[:L]], device='cuda'), use_cache=False, logits_to_keep=1)
        E = np.stack([ACC[l][:4] / ACC[l][4] for l in sorted(ACC)]); OUT[f'{name}__{L}'] = E
        print(f'[evt] {name} L {L}: top-1 flip rate median layer {np.median(E[:, 0]):.4f} mean {E[:, 0].mean():.4f} | FP margin {np.median(E[:, 1]):.3f} | max |dlogit| {np.median(E[:, 2]):.3f} | top-1 mass {np.median(E[:, 3]):.3f} | {time.time() - t0:.0f} s', flush=True)
    del mod; torch.cuda.empty_cache()
os.makedirs(os.path.dirname(a.out), exist_ok=True); np.savez(a.out, **OUT); print('[evt] saved', a.out, flush=True)
