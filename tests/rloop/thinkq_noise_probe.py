"""E-0036 (rloop T18, C-0123): final-mask noise deletion as an allocation choice.
Replays the KIVIFakeCache decode path for Qwen3-8B (s0le 5.155 weights, Hadamard K/V rotation, ThinK last-32-query key mask
computed on the old-key slice, sink 8 aligned to the K group, FP recent keys, FP16 V) per layer, for every
key bits b in {2,3,4,16} x prune depth p in {0,16,32,48,64} x final mask {on,off}, and measures the post-o_proj attention-output
error of the 64 continuation queries (positions P..P+63, causal access) against one FP16-KV reference (same weights).
16-bit = keys stored unquantized (masked only). V follows the real cache's v_bits=16 path (bf16 rounding when tokens leave the
FP window) for the reference and every option alike. Scoring and parity share replay_cache()/step_out(): per decode step, the
model's own attention kernel + o_proj on the replayed cache (v3, after audit round 0).
Sanity: (a) 16-bit p=0 err <= 1e-6 sig; (b) parity vs the real KIVIFakeCache (prefill + teacher-forced decode) at the first
and final scored positions; (c) planted noise on pruned channels only.
    python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 16 --parity --out save/rloop/T18_noise.npz"""
import argparse, csv, json, os, sys, time, types
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser()
ap.add_argument('--name', default='Qwen3-8B'); ap.add_argument('--out', required=True)
ap.add_argument('--budget', default='5.155'); ap.add_argument('--n_doc', type=int, default=16)
ap.add_argument('--prompt', type=int, default=8192); ap.add_argument('--n_q', type=int, default=64)
ap.add_argument('--layers', type=int, nargs='*', default=None); ap.add_argument('--parity', action='store_true')
ap.add_argument('--parity_cfgs', default='2:32,3:64'); ap.add_argument('--shuffle_seed', type=int, default=1)
a = ap.parse_args()
BITS = [2, 3, 4, 16]; DEPTHS = [0, 16, 32, 48, 64]; FMS = [1, 0]; GS = 128; SINK = 8; RES = 128
m = a.name; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ARCHS = f'save/awq_table/2611231600_{m}_{T_}_s0le/archs.csv'; AWQ = f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16'
for f in [ARCHS, AWQ, 'config/qwen3.json', f'{pth}/{m}', 'model/KIVICache.py', 'utils/func.py']:
    print(f'[input] {"OK  " if os.path.exists(f) else "MISS"} {f}', flush=True)
    assert os.path.exists(f), f
P, NQ = a.prompt, a.n_q; T = P + NQ
from accelerate import Accelerator
import model.KIVICache as KC
from evaluator import LlamaEvaluator
import model.kv_rotation as KR
from utils.func import process_dtype, compute_memory, compute_weight_memory
from utils.data import get_tokenizer
config = json.load(open('config/qwen3.json'))[m]
KR.self_test(); KR.enable_kv_rotation(parts='kv'); acc = Accelerator()
assert KC.fake_quant is KR._rotated_fake_quant, 'rotation not bound inside KIVICache'
import model.qwen3_kivi as MK
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=RES, attn_sink=SINK,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=AWQ)
from datasets import load_dataset
tok = get_tokenizer(f'{pth}/{m}', use_fast=True); G = load_dataset('launch/gov_report', 'plain_text', split='test').shuffle(seed=a.shuffle_seed); DOCS = []
for x in G:
    ids = tok(x['document'], add_special_tokens=False)['input_ids']
    if len(ids) >= T: DOCS.append(ids[:T])
    if len(DOCS) >= a.n_doc: break
assert len(DOCS) == a.n_doc, len(DOCS)
src = [r for r in csv.DictReader(open(ARCHS)) if r['budget'] == a.budget]; assert len(src) == 1, a.budget
arch = json.loads(src[0]['arch_json']); L = len(arch['q']['k']); LAYERS = list(range(L)) if not a.layers else a.layers

# ---- modeled cache bytes (utils/func.py compute_memory; K part per layer at n_token = T, residual 128, ThinK residual 32, sink 8)
def k_bytes(b, p):
    ar = {'q': {'w': arch['q']['w'], 'k': [[b, GS]] * L, 'v': [[16, GS]] * L}, 'p': {'k': [p] * L, 'v': [0] * L}}
    cache = compute_memory(ar, config, {'w': 128}, n_token=T, residual_length=RES, sink=SINK) - compute_weight_memory(ar, config, {'w': 128})
    nkv = int(config['linear_shape'][config['v_linear']][0]); v_part = L * T * nkv * 2
    return (cache - v_part) / L
BYTES = np.array([[k_bytes(b, p) for p in DEPTHS] for b in BITS]); CAP = k_bytes(3, 0)
print(f'[bytes] per-layer K bytes (rows bits {BITS}, cols depth {DEPTHS}); cap = 3-bit depth-0 = {CAP:.0f}\n{BYTES.round(0)}', flush=True)

class _Dummy:  # lets KIVIFakeCache._fake_quant_k_excl_sink run with a chosen (bits, group) without a model config
    def __init__(self, b): self.kivi_config = types.SimpleNamespace(k_group_size=[GS], k_bits=[b], k_quant_scheme='channel')

def replay_old_keys(Kp, keep, b, fm, plant=None):
    """Kp (1,nkv,P,D) model dtype; keep (1,nkv,D) bool or None (p = 0). Mirrors KIVIFakeCache._update_prefill for keys."""
    x = Kp * keep.unsqueeze(2).to(Kp.dtype) if keep is not None else Kp
    if b < 16:
        x = KC.KIVIFakeCache._fake_quant_k_excl_sink(_Dummy(b), x.contiguous(), 0, min(SINK, x.shape[2]))
    if plant is not None:
        x = x + plant * (~keep).unsqueeze(2).to(x.dtype)
    if fm and keep is not None:
        x = x * keep.unsqueeze(2).to(x.dtype)
    return x

def cache_values(Vp, vbits=16):
    """V as KIVIFakeCache stores it at v_bits (old part = all but last RES, fake_quant along token, FP sink restore)."""
    n_old = Vp.shape[2] - RES; old = Vp[:, :, :n_old].contiguous()
    q = KC.fake_quant(old, GS, vbits, 'token'); q = KC.KIVIFakeCache._restore_sink(q, old, min(SINK, n_old))
    return torch.cat([q, Vp[:, :, n_old:]], 2)

def keep_mask(K, Q, p):
    if p == 0: return None
    _, km = KC._think_key_pruner_query_driven(K[:, :, :P - RES], Q[:, :, :P], pruning_dim=p)
    return km

def replay_cache(Kold, Kdec, Vall, s):
    """SHARED by scoring and parity (sanity b). Cache contents seen by the attention of decode step s (query at P+s):
    K = replayed old keys (P) + decode keys P..P+s (FP, recent window); V = the real cache's value path: s tokens already rolled
    out of the RES-long FP window into token-wise fake_quant at v_bits = 16 (bf16 rounding; lazy_update runs after attention)."""
    return replay_keys(Kold, Kdec, s), replay_values(Vall, s)

def replay_keys(Kold, Kdec, s): return torch.cat([Kold, Kdec[:, :, :s + 1]], 2)
def replay_values(Vall, s): return torch.cat([cache_values(Vall[:, :, :P + s]), Vall[:, :, P + s:P + s + 1]], 2)

def step_out(att, q, K, V, with_in=False):
    """SHARED by scoring and parity: the model's own attention kernel (bf16) + o_proj for one decode query q (1,nh,1,D)."""
    fn = ALL_ATTENTION_FUNCTIONS[att.config._attn_implementation]
    o, _ = fn(att, q, K, V, None, dropout=0.0, scaling=att.scaling, sliding_window=getattr(att, 'sliding_window', None))
    o_in = o.reshape(1, 1, -1).contiguous().to(q.dtype); out = att.o_proj(o_in)
    return (out, o_in) if with_in else out

NB, ND = len(BITS), len(DEPTHS)
ERR = np.full((a.n_doc, L, NB, ND, 2), np.nan); SIG = np.full((a.n_doc, L), np.nan)
VGAP = np.full((a.n_doc, L), np.nan)   # diagnostic: ||ref(cache V path) - ref(raw V)||^2 = the 16-bit V rounding the reference shares with every option
PLANT = np.full((a.n_doc, L, 4), np.nan)  # base_on, plant_on, base_off, plant_off at b=2, p=32
STATE = {'doc': None}; _orig = MK.quant_kv_output; gen = torch.Generator(device='cuda')

def ref_hook(module, k, v, mask, query_states=None):
    l = module.layer_idx; d = STATE['doc']
    if d is None or l not in LAYERS: return _orig(module, k, v, mask, query_states=query_states)
    with torch.no_grad():
        Kp, Kdec, Vall = k[:, :, :P], k[:, :, P:T], v[:, :, :T]
        cfg = {}   # (i, j, fm, plant_idx) -> replayed old keys; plant_idx -1 = scored option
        for j, p in enumerate(DEPTHS):
            km = keep_mask(k, query_states, p)
            for i, b in enumerate(BITS):
                for fm in FMS:
                    if p == 0 and fm == 0: continue
                    cfg[(i, j, fm, -1)] = replay_old_keys(Kp, km, b, fm)
            if p == 32:  # sanity (c): plant N(0, std(K)) on pruned channels only, after quantization, at b = 2
                gen.manual_seed(1000 * d + l); noise = torch.randn(Kp.shape, generator=gen, device=k.device).to(k.dtype) * Kp.float().std().to(k.dtype)
                for c, (fm, pl) in enumerate([(1, None), (1, noise), (0, None), (0, noise)]):
                    cfg[(0, j, fm, c)] = replay_old_keys(Kp, km, 2, fm, plant=pl)
        z = lambda: torch.zeros((), device=k.device)
        acc = {key: z() for key in cfg}; sig, vg = z(), z()
        for s in range(NQ):
            q = query_states[:, :, P + s:P + s + 1]
            Kref, Vs = replay_cache(Kp, Kdec, Vall, s)          # reference: unquantized, unpruned keys; same cache value path
            ref = step_out(module, q, Kref, Vs).float(); sig += ref.pow(2).sum()
            vg += (ref - step_out(module, q, k[:, :, :P + s + 1], v[:, :, :P + s + 1]).float()).pow(2).sum()
            for key, Kold in cfg.items():   # = replay_cache(Kold, Kdec, Vall, s), with the option-independent V computed once per step
                acc[key] += (step_out(module, q, replay_keys(Kold, Kdec, s), Vs).float() - ref).pow(2).sum()
        SIG[d, l] = float(sig); VGAP[d, l] = float(vg)
        for (i, j, fm, c), e in acc.items():
            if c >= 0: PLANT[d, l, c] = float(e)
            else: ERR[d, l, i, j, 0 if fm else 1] = float(e)
        for i in range(NB): ERR[d, l, i, 0, 1] = ERR[d, l, i, 0, 0]   # p = 0: nothing pruned, the final mask is a no-op
    return _orig(module, k, v, mask, query_states=query_states)

MK.quant_kv_output = ref_hook
mod = ev.sample(arch); kc = mod.config.kivi_config
mod.config.quant_kv_output = False; mod.config.use_cache = False   # reference: FP16 K/V (quant_kv_output is a no-op), real s0le weights
t0 = time.time()
with torch.no_grad():
    for d, ids in enumerate(DOCS):
        STATE['doc'] = d; mod(torch.tensor([ids], device='cuda'), use_cache=False, logits_to_keep=1)
        print(f'[ref] doc {d}: {time.time() - t0:.0f} s; rel err (on) layer {LAYERS[0]} b2p0 {ERR[d, LAYERS[0], 0, 0, 0] / SIG[d, LAYERS[0]]:.4g}', flush=True)
STATE['doc'] = None; MK.quant_kv_output = _orig
SANITY_A = ERR[:, :, BITS.index(16), 0, 0] / SIG          # 16-bit, p = 0
print(f'[sanity a] max err/sig at 16-bit p=0 = {np.nanmax(SANITY_A):.3g} (pass <= 1e-6: {bool(np.nanmax(SANITY_A) <= 1e-6)})', flush=True)
on_same = np.nanmax(np.abs(PLANT[..., 1] - PLANT[..., 0]) / np.maximum(PLANT[..., 0], 1e-30)); off_chg = np.nanmin(np.abs(PLANT[..., 3] - PLANT[..., 2]) / np.maximum(PLANT[..., 2], 1e-30))
print(f'[sanity c] planted noise: max rel change mask-on {on_same:.3g}; min rel change mask-off {off_chg:.3g}', flush=True)

# ---- sanity (b): parity vs the real KIVIFakeCache on doc 0, prefill P tokens then teacher-forced decode of NQ tokens
PAR = {}
if a.parity:
    CAP_L = set(LAYERS); REC = {}; STEP = {'s': None}; _upd = KC.KIVIFakeCache.update
    def upd(self, key_states, value_states, layer_idx, cache_kwargs=None):
        out = _upd(self, key_states, value_states, layer_idx, cache_kwargs)
        if layer_idx in CAP_L:
            r = REC.setdefault(layer_idx, {'kd': [], 'vd': [], 'ret': {}, 'q': {}, 'o': {}})
            s = STEP['s']
            if s is None:
                r['K'], r['V'], r['Q'] = key_states.clone(), value_states.clone(), cache_kwargs['query_states'].clone()
            else:
                r['kd'].append(key_states.clone()); r['vd'].append(value_states.clone())
                if s in (0, NQ - 1): r['ret'][s] = (out[0].clone(), out[1].clone()); r['q'][s] = cache_kwargs['query_states'].clone()
        return out
    KC.KIVIFakeCache.update = upd
    hooks = []
    for l in LAYERS:
        att = mod.model.layers[l].self_attn
        def oh(mo, inp, out, l=l):
            if STEP['s'] in (0, NQ - 1): REC[l]['o'][STEP['s']] = (inp[0].clone(), out.clone())
        hooks.append(att.o_proj.register_forward_hook(oh))
    ids = DOCS[0]
    for cfg_s in a.parity_cfgs.split(','):
        b, p = map(int, cfg_s.split(':')); REC.clear()
        kc.k_bits = [b] * L; kc.k_group_size = [GS] * L; kc.v_bits = [16] * L; kc.v_group_size = [GS] * L
        kc.k_pruning_dim = [p] * L; kc.v_pruning_dim = [0] * L; kc.enable_think = True; kc.residual_length = RES; kc.sink = SINK; kc.packing = False
        mod.config.quant_kv_output = False; mod.config.use_cache = True
        cache = KC.KIVIFakeCache(kc)
        with torch.no_grad():
            STEP['s'] = None; mod(torch.tensor([ids[:P]], device='cuda'), past_key_values=cache, use_cache=True, logits_to_keep=1)
            for s in range(NQ):
                STEP['s'] = s; mod(torch.tensor([[ids[P + s]]], device='cuda'), past_key_values=cache, use_cache=True, logits_to_keep=1)
        STEP['s'] = None
        for l in LAYERS:
            r = REC[l]; att = mod.model.layers[l].self_attn; K, V, Q = r['K'], r['V'], r['Q']
            km = keep_mask(K, Q, p); real_km = cache.key_keep_mask_cache[l]
            mask_match = bool(torch.equal(km, real_km)) if km is not None else real_km is None
            Kold = replay_old_keys(K, km, b, 1)
            kd = torch.cat(r['kd'], 2); Vall = torch.cat([V] + r['vd'], 2)
            for s in (0, NQ - 1):
                Kmine, Vmine = replay_cache(Kold, kd, Vall, s)               # the scored replay's cache builder
                rk, rv = r['ret'][s]
                kmax = float((Kmine.float() - rk.float()).abs().max()); vmax = float((Vmine.float() - rv.float()).abs().max())
                real_in, real = r['o'][s]
                with torch.no_grad(): mine, o_in = step_out(att, r['q'][s], Kmine, Vmine, with_in=True)   # the scored replay's output function
                relerr = float((mine.float() - real.float()).norm() / real.float().norm())
                rel_in = float((o_in.float() - real_in.float()).norm() / real_in.float().norm())
                PAR[(b, p, l, s)] = dict(mask_match=mask_match, key_maxabs=kmax, val_maxabs=vmax, out_relerr=relerr, attn_in_relerr=rel_in)
                print(f'[parity] b{b} p{p} layer {l} pos {P + s}: mask_match {mask_match} key_maxabs {kmax:.3g} val_maxabs {vmax:.3g} out_relerr {relerr:.3g} (pre-o_proj {rel_in:.3g}; via scored-path replay_cache + step_out)', flush=True)
        del cache; torch.cuda.empty_cache()
    for h in hooks: h.remove()
    KC.KIVIFakeCache.update = _upd
pk = sorted(PAR)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
np.savez(a.out, err=ERR, sig=SIG, bytes=BYTES, cap=CAP, bits=np.array(BITS), depths=np.array(DEPTHS), final_mask=np.array([1, 0]), layers=np.array(LAYERS),
         plant=PLANT, sanity_fp_p0_err=SANITY_A, v_round_gap=VGAP,
         parity_keys=np.array(pk).reshape(-1, 4), parity_mask_match=np.array([PAR[k]['mask_match'] for k in pk]),
         parity_key_maxabs=np.array([PAR[k]['key_maxabs'] for k in pk]), parity_val_maxabs=np.array([PAR[k]['val_maxabs'] for k in pk]),
         parity_out_relerr=np.array([PAR[k]['out_relerr'] for k in pk]), parity_attn_in_relerr=np.array([PAR[k]['attn_in_relerr'] for k in pk]),
         doc_ids_head=np.array([d[:8] for d in DOCS]))
print('[probe] saved', a.out, f'{time.time() - t0:.0f} s', flush=True)
