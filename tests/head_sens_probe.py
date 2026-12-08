"""11-30 PER-HEAD K SENSITIVITY PROBE (precondition for the head-granular K axis; PROJECT.md 11-30 12:4x).
Theory: KIVI uniform K quantisation error ~ (range / (2^b - 1))^2, so a head's error at 2 / 3 / 4 bits is ~ 5.44 / 1 / 0.22 x its 3-bit
error. Splitting a 3-bit layer's heads into equal numbers at 4 and 2 bits (same memory) raises the error of an AVERAGE head pair 2.83x;
it can only lower the layer's error if the heads moved to 4 bits are > (5.44 - 1) / (1 - 0.22) = 5.7x more sensitive than the heads
moved to 2. The random DOE (headdoe, 11-30) measured the convexity side (every random split lowered the RULER margin); this probe
measures the heterogeneity side on CALIBRATION text (gov_report test, 16 docs x 4096 tokens; no benchmark data).
For the s0le arch at a budget (real W, KV bits / group sizes, ThinK pruning, Hadamard KV rotation, single-shot fake-quant path with the
last 128 tokens FP), at every layer and KV head: K at 2 / 3 / 4 bits (that layer only, group size of the arch) vs K unquantised, attention
output of the head's query group over the last 512 queries: rel = |dO|^2 / |O|^2, oerr = |W_o,h dO|^2 (post o_proj), kl = KL(A || A_b).
    python tests/head_sens_probe.py --budget_idx 3 6 --out save/headsens/Qwen3-8B.npz"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
ap.add_argument('--budget_idx', type=int, nargs='+', default=[3, 6]); ap.add_argument('--n_doc', type=int, default=16); ap.add_argument('--seq', type=int, default=4096)
ap.add_argument('--tail', type=int, default=512); ap.add_argument('--doc_min', type=int, default=0); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
from utils.data import get_tokenizer
import model.qwen3_kivi as Q3
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=0); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= max(a.seq, a.doc_min): DOCS.append(ids[:a.seq])
    if len(DOCS) >= a.n_doc: break
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv')))
_orig = Q3.quant_kv_output; ACC = {}; BITS = (2, 3, 4)


def probe(module, k, v, mask, query_states=None):
    kr, vr = _orig(module, k, v, mask, query_states=query_states)                     # the real path (this arch's bits), used by the forward
    l = module.layer_idx; cfg = module.config.kivi_config; b0 = cfg.k_bits[l]; tl = a.tail
    q = query_states[:, :, -tl:].float(); nh, nkv = q.shape[1], k.shape[1]; rep = nh // nkv; Tk = k.shape[2]
    keypos = torch.arange(Tk, device=q.device); qpos = torch.arange(Tk - tl, Tk, device=q.device); causal = keypos[None, :] > qpos[:, None]
    V = vr.float().repeat_interleave(rep, 1)
    def attn(kk):
        s = (q @ kk.float().repeat_interleave(rep, 1).transpose(-1, -2)) * module.scaling; s = s.masked_fill(causal, float('-inf')); A = s.softmax(-1)
        return A, A @ V
    try:
        cfg.k_bits[l] = 16; kf, _ = _orig(module, k, v, mask, query_states=query_states); Af, Of = attn(kf)
        Wo = getattr(module.o_proj, 'weight', None); D = q.shape[-1]
        ok = Wo is not None and Wo.dim() == 2 and Wo.shape[1] == nh * D; Wo = Wo.float().view(Wo.shape[0], nh, D) if ok else None
        r = ACC.setdefault(l, dict(num=np.zeros((nkv, 3)), den=np.zeros(nkv), oerr=np.zeros((nkv, 3)), kl=np.zeros((nkv, 3)), n=0, b0=int(b0) if not isinstance(b0, list) else -1))
        on = (Of ** 2).sum((-1, -2))[0].view(nkv, rep).sum(-1); r['den'] += on.cpu().numpy(); r['n'] += 1
        for j, b in enumerate(BITS):
            cfg.k_bits[l] = b; kb, _ = _orig(module, k, v, mask, query_states=query_states); Ab, Ob = attn(kb); dO = (Ob - Of)[0]          # [nh, tl, D]
            r['num'][:, j] += (dO ** 2).sum((-1, -2)).view(nkv, rep).sum(-1).cpu().numpy()
            if ok: r['oerr'][:, j] += torch.einsum('htd,ohd->hto', dO, Wo).pow(2).sum((-1, -2)).view(nkv, rep).sum(-1).cpu().numpy()
            kl = (Af * (Af.clamp_min(1e-12).log() - Ab.clamp_min(1e-12).log())).sum(-1).mean(-1)[0]; r['kl'][:, j] += kl.view(nkv, rep).mean(-1).cpu().numpy()
            del kb, Ab, Ob, dO
    finally:
        cfg.k_bits[l] = b0
    return kr, vr


Q3.quant_kv_output = probe; OUT = {}
for bi in a.budget_idx:
    arch = json.loads(src[bi]['arch_json']); ACC.clear(); t0 = time.time()
    mod = ev.sample(arch); mod.config.kivi_config.residual_length = 128; mod.config.quant_kv_output = True; mod.config.use_cache = False
    with torch.no_grad():
        for d in DOCS: mod(torch.tensor([d], device='cuda'), use_cache=False, logits_to_keep=1)
    L = sorted(ACC); OUT[src[bi]['budget']] = dict(rel=np.stack([ACC[l]['num'] / ACC[l]['den'][:, None] for l in L]), oerr=np.stack([ACC[l]['oerr'] for l in L]) / a.n_doc,
                                                  kl=np.stack([ACC[l]['kl'] for l in L]) / a.n_doc, kbits=np.array([x[0] for x in arch['q']['k']]), kgs=np.array([x[1] for x in arch['q']['k']]))
    R = OUT[src[bi]['budget']]['rel']; print(f'[hsens] budget {src[bi]["budget"]}: {len(L)} layers, {time.time() - t0:.0f} s; rel err at 2/3/4 bits (median over heads) '
                                             f'{np.median(R[..., 0]):.4f} / {np.median(R[..., 1]):.4f} / {np.median(R[..., 2]):.4f}', flush=True)
    del mod; torch.cuda.empty_cache()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez(a.out, **{f'{b}__{k}': v for b, d in OUT.items() for k, v in d.items()}); print('[hsens] saved', a.out, flush=True)
