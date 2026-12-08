"""E-0045 exec_8: is the chunked-prefill gap KIVI semantics (a) or a bug in the chunked path (b)?

Same prompts / chunk layout / KIVI config as longctx_validate.py (16K json_kv needle, chunks = [P mod 2048] + 2048s,
KIVI 2-bit g128 K channel / V token, ThinK K 64, sink 8). Runs (each: prefill, 64 greedy tokens):
  fp_full, fp_chunked, fp_chunked_tailrem (chunks 2048s + remainder last)  plain bf16 model, transformers' DynamicCache
  fake_{full,chunked}_R128          the exec_7 configuration (residual 128)
  fake_{full,chunked}_Rbig          residual = whole prompt + 64 rounded up to 128: nothing is quantized during prefill or decode
  fake_{full,chunked}_R128_nothink  residual 128, ThinK off (quantization only)
  packed_{full,chunked}_Rbig, packed_chunked_R128   packed cache (errors recorded; tf4 may lack the kernel)
Per run vs fp_full: step-0 top-1 equal, max |dlogit|, JSD (full vocab), step-0 log p / margin, first greedy divergence, exact.
Layer-0 cache (K / V for layer 0 do not depend on attention): fp_full vs fp_chunked (positions / rotary), fake full vs chunked
(R128_nothink: same quantization groups expected; Rbig: all FP) -> max |d| on the region quantized in both / FP in both.
  python3 -u chunk_diag.py --model llama|qwen3 --out <dir> --inputs <dir> [--L 16384]"""
import argparse, gc, json, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['qwen3', 'llama']); ap.add_argument('--out', required=True)
ap.add_argument('--inputs', required=True); ap.add_argument('--L', type=int, default=16384)
ap.add_argument('--chunk', type=int, default=2048); ap.add_argument('--yarn', type=float, default=4.0)
ap.add_argument('--new', type=int, default=64); ap.add_argument('--runs', default='all')
a = ap.parse_args(); a.out = os.path.abspath(a.out); a.inputs = os.path.abspath(a.inputs); os.makedirs(a.out, exist_ok=True)
SEARCH = os.environ.get('LC_SEARCH', '/NAS/SJ/actquant/search_tf5')
os.chdir(SEARCH); sys.path.insert(0, SEARCH)
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch, transformers
TF5 = int(transformers.__version__.split('.')[0]) >= 5
if TF5:
    import model.tf5.attention as ATT
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
from transformers import AutoTokenizer
import utils.func as UF

HF = os.environ.get('LC_HF', '/SSD/huggingface')
MP = {'qwen3': f'{HF}/Qwen/Qwen3-8B', 'llama': f'{HF}/meta-llama/Llama-3.1-8B-Instruct'}
TINY = os.environ.get('CD_TINY') == '1'  # CPU: tiny random model (2 layers), fp32, real tokenizer + prompt; old vs new stack bitwise
NBLK = {'qwen3': 36, 'llama': 32} if not TINY else {'qwen3': 2, 'llama': 2}
dev = torch.device('cpu' if TINY else 'cuda:0')
CU = not TINY
tok = AutoTokenizer.from_pretrained(MP[a.model], use_fast=True)
d = torch.load(os.path.join(a.inputs, f'prompt_{a.model}_{a.L}.pt')); IDS, ANSWER = d['ids'], d['answer']
P = int(IDS.shape[0]); RBIG = ((P + a.new + 127) // 128) * 128

YARN_KW = {}
if TINY:
    a.yarn = 0  # tiny: plain rope on both stacks (the YaRN loaders differ by stack; not under test here)
if a.model == 'qwen3' and a.yarn:  # identical to longctx_validate.py
    YARN_KW['max_position_embeddings'] = int(32768 * a.yarn)
    if TF5:
        from transformers import AutoConfig
        YARN_KW['rope_parameters'] = dict(AutoConfig.from_pretrained(MP[a.model]).rope_parameters, rope_type='yarn',
                                          factor=float(a.yarn), original_max_position_embeddings=32768)
    else:
        UF.ROPE_YARN = float(a.yarn)
if TINY:
    from transformers import AutoConfig, AutoModelForCausalLM
    c = AutoConfig.from_pretrained(MP[a.model], **YARN_KW)
    c.num_hidden_layers = 2; c.hidden_size = 128; c.intermediate_size = 256; c.num_attention_heads = 4
    c.num_key_value_heads = 2; c.head_dim = 128
    torch.manual_seed(0)
    M = AutoModelForCausalLM.from_config(c, attn_implementation='sdpa', torch_dtype=torch.float32); M.eval()
else:
    M = UF.get_hfmodel(MP[a.model], dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa', **YARN_KW); M.eval()
info = dict(model=a.model, tf5=TF5, torch=torch.__version__, transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(0) if CU else 'cpu', attn_implementation=M.config._attn_implementation, P=P, RBIG=RBIG,
            rotary_attention_scaling=float(getattr(M.model.rotary_emb, 'attention_scaling', float('nan'))),
            kv_stride_keep=os.environ.get('KV_STRIDE_KEEP', '1(default)'))
print('[cd] ' + json.dumps(info), flush=True)
EOS = M.generation_config.eos_token_id; EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])


def set_kivi(packing, R, think):
    from model.replace import replace_kv_cache
    if not hasattr(M.config, 'kivi_config'):
        replace_kv_cache(M, tok, method=['kivi', 'think'], n_block=NBLK[a.model], k_quant_scheme='channel',
                         v_quant_scheme='token', residual_length=128, packing=packing, quant_kv_output=False,
                         k_pruning_dim=0, v_pruning_dim=0, sink=8)
    kc = M.config.kivi_config; n = NBLK[a.model]
    kc.k_bits = [2] * n; kc.v_bits = [2] * n; kc.k_group_size = [128] * n; kc.v_group_size = [128] * n
    kc.k_pruning_dim = [64 if think else 0] * n; kc.v_pruning_dim = [0] * n; kc.enable_think = bool(think)
    kc.packing = packing; kc.residual_length = R
    M.config.quant_kv_output = False


def chunks(layout):
    if layout == 'remfirst':  # longctx_validate.py (exec_6)
        f = P % a.chunk or a.chunk
        return [(0, f)] + [(s, s + a.chunk) for s in range(f, P, a.chunk)]
    return [(s, min(s + a.chunk, P)) for s in range(0, P, a.chunk)]  # 2048s, remainder last


def l0(cache):
    """layer-0 (K, V, n_quant_K, n_quant_V) on CPU float32 as stored (fake: [quant | full] along T; fp: plain)."""
    if hasattr(cache, 'key_states_quant_trans_cache'):
        kq, kf = cache.key_states_quant_trans_cache[0], cache.key_states_full_cache[0]
        vq, vf = cache.value_states_quant_cache[0], cache.value_states_full_cache[0]
        K = torch.cat([t for t in (kq, kf) if isinstance(t, torch.Tensor)], 2)
        V = torch.cat([t for t in (vq, vf) if isinstance(t, torch.Tensor)], 2)
        nk = kq.shape[2] if isinstance(kq, torch.Tensor) else 0
        nv = vq.shape[2] if isinstance(vq, torch.Tensor) else 0
        return K.float().cpu(), V.float().cpu(), nk, nv
    if hasattr(cache, 'layers'):
        return cache.layers[0].keys.float().cpu(), cache.layers[0].values.float().cpu(), 0, 0
    return cache.key_cache[0].float().cpu(), cache.value_cache[0].float().cpu(), 0, 0


def run(name, style, mode, R=128, think=True, layout='remfirst'):
    if mode == 'fp':
        assert not hasattr(M.config, 'kivi_config'), 'fp runs must come before the KIVI conversion'
    else:
        set_kivi(mode == 'packed', R, think)
    x = IDS.view(1, -1).to(dev)
    gc.collect(); CU and torch.cuda.empty_cache()
    if TF5:
        ATT.reset_backend_log()
    t0 = time.time(); cache = None
    if style == 'full':
        o = M(x, use_cache=True, logits_to_keep=1); cache = o.past_key_values
    else:
        for s, e in chunks(layout):
            o = M(x[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1); cache = o.past_key_values
    last = o.logits[0, -1].float()
    CU and torch.cuda.synchronize(); pre_s = time.time() - t0
    step0 = last.cpu()
    c0 = l0(cache) if mode != 'packed' else None  # packed caches hold packed ints
    gen, lps, mgs = [], [], []
    for step in range(a.new):
        lp = torch.log_softmax(last, -1); t2 = torch.topk(last, 2)
        t = int(t2.indices[0]); gen.append(t); lps.append(float(lp[t])); mgs.append(float(t2.values[0] - t2.values[1]))
        if step == a.new - 1:
            break
        o = M(torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True); cache = o.past_key_values
        last = o.logits[0, -1].float()
    text = tok.decode(gen, skip_special_tokens=True)
    r = dict(name=name, style=style, mode=mode, R=R if mode != 'fp' else None, think=think if mode != 'fp' else None,
             layout=layout if style == 'chunked' else None, n_chunks=len(chunks(layout)) if style == 'chunked' else 1,
             prefill_s=pre_s, gen_ids=gen, lp=lps, margin=mgs, text=text, exact=bool(ANSWER in text),
             cache_type=type(cache).__name__, backend=(ATT.backend_log() if TF5 else None), error=None)
    del cache, o; gc.collect(); CU and torch.cuda.empty_cache()
    return r, step0, c0


def jsd(p_logits, q_logits):
    p = torch.softmax(p_logits.double(), -1); q = torch.softmax(q_logits.double(), -1); m = 0.5 * (p + q)
    kl = lambda u, v: float((u * (torch.log(u.clamp_min(1e-300)) - torch.log(v.clamp_min(1e-300)))).sum())  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def cmp_l0(A, B):
    """A, B = l0() tuples. Regions along T: quantized in both [0, min nq), FP in both [max nq, T)."""
    if A is None or B is None:
        return None
    out = {}
    for j, kind in ((0, 'K'), (1, 'V')):
        ta, tb = A[j], B[j]; T = min(ta.shape[2], tb.shape[2]); na, nb = A[2 + j], B[2 + j]
        lo, hi = min(na, nb), max(na, nb)
        dd = (ta[:, :, :T] - tb[:, :, :T]).abs()
        out[kind] = dict(T=[int(ta.shape[2]), int(tb.shape[2])], n_quant=[int(na), int(nb)],
                         max_abs_both_quant=float(dd[:, :, :lo].max()) if lo else None,
                         frac_neq_both_quant=float((dd[:, :, :lo] > 0).float().mean()) if lo else None,
                         max_abs_both_fp=float(dd[:, :, hi:].max()) if T > hi else None,
                         frac_neq_both_fp=float((dd[:, :, hi:] > 0).float().mean()) if T > hi else None,
                         mixed_positions=int(hi - lo), ref_absmax=float(ta.abs().max()))
    return out


PLAN = [('fp_full', 'full', 'fp', {}), ('fp_chunked', 'chunked', 'fp', {}),
        ('fp_chunked_tailrem', 'chunked', 'fp', dict(layout='tailrem')),
        ('fake_full_R128', 'full', 'fake', {}), ('fake_chunked_R128', 'chunked', 'fake', {}),
        ('fake_full_Rbig', 'full', 'fake', dict(R=RBIG)), ('fake_chunked_Rbig', 'chunked', 'fake', dict(R=RBIG)),
        ('fake_full_R128_nothink', 'full', 'fake', dict(think=False)),
        ('fake_chunked_R128_nothink', 'chunked', 'fake', dict(think=False)),
        ('packed_full_Rbig', 'full', 'packed', dict(R=RBIG)), ('packed_chunked_Rbig', 'chunked', 'packed', dict(R=RBIG)),
        ('packed_full_R128', 'full', 'packed', {}), ('packed_chunked_R128', 'chunked', 'packed', {})]
if a.runs != 'all':
    keep = set(a.runs.split(',')); PLAN = [p for p in PLAN if p[0] in keep]
ROWS = open(os.path.join(a.out, f'rows_{a.model}.jsonl'), 'w')
S0, C0, REF = {}, {}, None
for name, style, mode, kw in PLAN:
    try:
        r, s0, c0 = run(name, style, mode, **kw)
        S0[name] = s0; C0[name] = c0
    except Exception as e:  # noqa: BLE001
        r = dict(name=name, style=style, mode=mode, error=f'{type(e).__name__}: {str(e)[:500]}')
        gc.collect(); CU and torch.cuda.empty_cache()
    if name == 'fp_full':
        REF = r
    if r.get('error') is None and REF is not None:
        ref = S0['fp_full']; s0 = S0[name]
        r['vs_fp_full'] = dict(top1_equal=bool(int(s0.argmax()) == int(ref.argmax())),
                               max_abs_dlogit=float((s0 - ref).abs().max()), jsd_step0=jsd(ref, s0),
                               first_divergence=next((i for i, (u, v) in enumerate(zip(r['gen_ids'], REF['gen_ids'])) if u != v), None))
    ROWS.write(json.dumps(r, default=str) + '\n'); ROWS.flush()
    print('[cd] ' + json.dumps({k: r.get(k) for k in ('name', 'error', 'exact', 'vs_fp_full', 'prefill_s')}, default=str) +
          f' lp0={r.get("lp", [None])[0]} m0={r.get("margin", [None])[0]}', flush=True)
PAIRS = [('fp_full', 'fp_chunked'), ('fp_full', 'fp_chunked_tailrem'), ('fake_full_R128', 'fake_chunked_R128'),
         ('fake_full_Rbig', 'fake_chunked_Rbig'), ('fake_full_R128_nothink', 'fake_chunked_R128_nothink'),
         ('fp_full', 'fake_full_Rbig'), ('fp_chunked', 'fake_chunked_Rbig')]
L0 = {f'{x}|{y}': cmp_l0(C0.get(x), C0.get(y)) for x, y in PAIRS if x in C0 and y in C0}
STEP0 = {f'{x}|{y}': dict(max_abs_dlogit=float((S0[x] - S0[y]).abs().max()), jsd=jsd(S0[x], S0[y]),
                          top1_equal=bool(int(S0[x].argmax()) == int(S0[y].argmax())))
         for x, y in PAIRS if x in S0 and y in S0}
torch.save(S0, os.path.join(a.out, f'step0_{a.model}.pt')) if TINY else None
json.dump(dict(info=info, layer0_cache=L0, step0_pairs=STEP0), open(os.path.join(a.out, f'pairs_{a.model}.json'), 'w'), indent=1)
print('[cd] PAIRS ' + json.dumps(STEP0), flush=True)
print('[cd] L0 ' + json.dumps(L0), flush=True)
print('[cd] DONE', flush=True)
