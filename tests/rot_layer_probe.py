"""11-30 PER-LAYER KV ROTATION PROBE (precondition for a 4th search axis: Hadamard rotation ON / OFF per layer and tensor; PROJECT.md 11-30).
Evidence: docs/tests_findings.md (rot x ThinK) -- rotation helps quantisation in the deployable band but turns harmful at prune = 64;
the s0le picks put K prune = 64 in 11-19 of 36 layers (11-30 ksarch). For each s0le arch (real W, KV bits / groups, ThinK, single-shot
fake-quant path, last 128 FP), per layer: attention-output error (post o_proj, last 512 queries, 16 gov_report TEST docs x 4096) vs the
unquantised, unpruned K / V, under 4 settings: rotate K and V (the current global setting), K plain, V plain, both plain.
    python tests/rot_layer_probe.py --budget_idx 0 1 2 3 4 5 6 7 8 9 --out save/rotlayer/Qwen3-8B.npz"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
ap.add_argument('--budget_idx', type=int, nargs='+', default=list(range(10))); ap.add_argument('--n_doc', type=int, default=16); ap.add_argument('--seq', type=int, default=4096)
ap.add_argument('--tail', type=int, default=512); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
import model.kv_rotation as KR
from utils.func import process_dtype
from utils.data import get_tokenizer
import model.kivi_utils as KU
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json'}[m]))[m]
KR.self_test(); KR.enable_kv_rotation(parts='kv'); acc = Accelerator()
if 'Qwen3' in m: import model.qwen3_kivi as MK
else: import model.llama_kivi as MK
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= a.seq: DOCS.append(ids[:a.seq])
    if len(DOCS) >= a.n_doc: break
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv')))
_orig = MK.quant_kv_output; ROT = KU.fake_quant; PLAIN = KR._STATE['orig']; ACC = {}
SETS = [('rotKV', False, False), ('plainK', True, False), ('plainV', False, True), ('plainKV', True, True)]
def dispatch(pk, pv):
    def fq(inp, group_size, bits, along='channel', attention_mask=None):
        return (PLAIN if ((along == 'channel' and pk) or (along == 'token' and pv)) else ROT)(inp, group_size, bits, along, attention_mask=attention_mask)
    return fq
def probe(module, k, v, mask, query_states=None):
    kr, vr = _orig(module, k, v, mask, query_states=query_states)
    l = module.layer_idx; cfg = module.config.kivi_config; tl = a.tail; saved = (cfg.k_bits[l], cfg.v_bits[l], cfg.k_pruning_dim[l], cfg.v_pruning_dim[l])
    q = query_states[:, :, -tl:].float(); nh, nkv = q.shape[1], k.shape[1]; rep = nh // nkv; Tk = k.shape[2]
    causal = torch.arange(Tk, device=q.device)[None, :] > torch.arange(Tk - tl, Tk, device=q.device)[:, None]
    def out(kk, vv):
        s = (q @ kk.float().repeat_interleave(rep, 1).transpose(-1, -2)) * module.scaling; A = s.masked_fill(causal, float('-inf')).softmax(-1)
        return A @ vv.float().repeat_interleave(rep, 1)
    Wo = module.o_proj.weight.float(); D = q.shape[-1]; Wo = Wo.view(Wo.shape[0], nh, D)
    try:
        cfg.k_bits[l] = cfg.v_bits[l] = 16; cfg.k_pruning_dim[l] = cfg.v_pruning_dim[l] = 0; kf, vf = _orig(module, k, v, mask, query_states=query_states); Of = out(kf, vf)
        cfg.k_bits[l], cfg.v_bits[l], cfg.k_pruning_dim[l], cfg.v_pruning_dim[l] = saved
        r = ACC.setdefault(l, np.zeros(len(SETS) + 1))
        r[-1] += float(torch.einsum('htd,ohd->to', Of[0], Wo).pow(2).sum())
        for j, (_, pk, pv) in enumerate(SETS):
            KU.fake_quant = dispatch(pk, pv); ks, vs = _orig(module, k, v, mask, query_states=query_states); KU.fake_quant = ROT
            r[j] += float(torch.einsum('htd,ohd->to', (out(ks, vs) - Of)[0], Wo).pow(2).sum())
    finally:
        KU.fake_quant = ROT; cfg.k_bits[l], cfg.v_bits[l], cfg.k_pruning_dim[l], cfg.v_pruning_dim[l] = saved
    return kr, vr
MK.quant_kv_output = probe; OUT = {}
for bi in a.budget_idx:
    arch = json.loads(src[bi]['arch_json']); ACC.clear(); t0 = time.time()
    mod = ev.sample(arch); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
    with torch.no_grad():
        for d in DOCS: mod(torch.tensor([d], device='cuda'), use_cache=False, logits_to_keep=1)
    E = np.stack([ACC[l] for l in sorted(ACC)]); b = src[bi]['budget']
    OUT[b] = dict(err=E[:, :-1], sig=E[:, -1], kbits=np.array([x[0] for x in arch['q']['k']]), vbits=np.array([x[0] for x in arch['q']['v']]), kp=np.array(arch['p']['k']), vp=np.array(arch['p']['v']))
    tot = E[:, :-1].sum(0); best = E[:, :-1].min(1).sum()
    print(f'[rot] budget {b}: total attn-out error ' + ' '.join(f'{n} {t / tot[0]:.3f}' for (n, _, _), t in zip(SETS, tot)) + f' | per-layer best {best / tot[0]:.3f} | {time.time() - t0:.0f} s', flush=True)
    del mod; torch.cuda.empty_cache()
os.makedirs(os.path.dirname(a.out), exist_ok=True); np.savez(a.out, **{f'{b}__{k}': v for b, d in OUT.items() for k, v in d.items()}); print('[rot] saved', a.out, flush=True)
