"""E-0045 rev 1-2 (D-028 / D-029): long-context validation of the attention path, prefill + 64-token greedy decode.

Same script on both stacks from the search_tf5 tree (transformers 4.51.3 -> 4.x path; 5.26 -> model/tf5 + Blackwell policy).
Per model, length L in --lengths (context incl. the 64 generated tokens = L, prompt = L - 64), mode and prefill style:
  mode fp      plain bf16 model, transformers' own cache (FP16 reference for JSD), full prefill only
  mode fake    KIVI 2-bit g128 (K channel / V token), ThinK K 64 dims, sink 8, residual 128, packing=False (fake-quant decode)
  mode packed  the same with packing=True (packed KIVI cache + GEMV decode)
  style full     one prefill forward of the whole prompt (square causal: no mask)
  style chunked  prefill of the first P mod --chunk tokens (or --chunk), then --chunk-token chunks over the cache (offset causal: masked)
  style forced   as full, but decode is teacher-forced with the fp run's greedy ids (same stack): 64 identically
                 conditioned steps for JSD to FP16 (the free-run styles condition on their own tokens)
Prompt: synthetic json_kv (seeded UUID pairs, needle at depth 0.5), token ids saved / reused via --inputs so every stack
and GPU reads identical ids (sha256 recorded). Qwen3: YaRN factor --yarn over 32,768 (its model card; 4.0 -> 131,072).
Recorded per run: peak memory of prefill and of decode (GiB, torch max_memory_allocated, weights included and the weight
baseline), seconds, the attention backend per phase (tf5: model.tf5.attention.backend_log; tf4: the attn implementation),
generated ids / text / exact match, per-step chosen log p, top-1/top-2 margin, top-256 log-probs per step (npz).
A run that fails (OOM, policy error) is recorded with its error and the next run starts.
  python3 -u longctx_validate.py --model llama|qwen3 --out <dir> [--lengths 16384,32768,65536,131072]
         [--modes fp,fake,packed] [--styles full,chunked] [--attn sdpa|flash_attention_2] [--inputs <dir>] [--chunk 2048]"""
import argparse, gc, hashlib, json, os, random, subprocess, sys, time, uuid
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['qwen3', 'llama']); ap.add_argument('--out', required=True)
ap.add_argument('--lengths', default='16384,32768,65536,131072'); ap.add_argument('--modes', default='fp,fake,packed')
ap.add_argument('--styles', default='full,chunked,forced'); ap.add_argument('--attn', default='sdpa')
ap.add_argument('--inputs', default=None); ap.add_argument('--chunk', type=int, default=2048)
ap.add_argument('--yarn', type=float, default=4.0); ap.add_argument('--new', type=int, default=64)
ap.add_argument('--topk', type=int, default=256)
a = ap.parse_args(); a.out = os.path.abspath(a.out); a.inputs = os.path.abspath(a.inputs) if a.inputs else None
os.makedirs(a.out, exist_ok=True)
SEARCH = os.environ.get('LC_SEARCH', '/NAS/SJ/actquant/search_tf5')
TINY = os.environ.get('LC_TINY') == '1'  # CPU dry run of this script: tiny random model, real tokenizer (no GPU numbers)
os.chdir(SEARCH); sys.path.insert(0, SEARCH)
os.environ.setdefault("USE_HUB_KERNELS", "0")  # tf5 from_pretrained kernelize()s by default -> hub download (offline fails) and swaps layers
import torch, transformers
TF5 = int(transformers.__version__.split('.')[0]) >= 5
if TF5:
    import model.tf5 as MT5
    import model.tf5.attention as ATT
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
from transformers import AutoTokenizer
import utils.func as UF

HF = os.environ.get('LC_HF', '/SSD/huggingface')
MP = {'qwen3': f'{HF}/Qwen/Qwen3-8B', 'llama': f'{HF}/meta-llama/Llama-3.1-8B-Instruct'}
NBLK = {'qwen3': 36, 'llama': 32} if not TINY else {'qwen3': 2, 'llama': 2}
dev = torch.device('cpu' if TINY else 'cuda:0')
GiB = 2 ** 30
CU = not TINY
mem_alloc = (lambda: torch.cuda.memory_allocated()) if CU else (lambda: 0)
mem_peak = (lambda: torch.cuda.max_memory_allocated()) if CU else (lambda: 0)
reset_peak = torch.cuda.reset_peak_memory_stats if CU else (lambda: None)
sync = torch.cuda.synchronize if CU else (lambda: None)
empty = torch.cuda.empty_cache if CU else (lambda: None)


def smi():
    try:
        return subprocess.run(['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0],
                               '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


info = dict(model=a.model, tf5=TF5, torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if CU else 'cpu', capability=list(torch.cuda.get_device_capability(0)) if CU else None,
            nvidia_smi=smi() if CU else None,
            host=os.uname().nodename, slurm_job=os.environ.get('SLURM_JOB_ID'), gs15_gpus=os.environ.get('GS15_GPUS'),
            attn_requested=a.attn, tf5_attn=(MT5.ATTN if TF5 else None),
            sdpa_policy=os.environ.get('ACTQUANT_SDPA_POLICY', 'on') if TF5 else None, args=vars(a))
try:
    import flash_attn; info['flash_attn'] = flash_attn.__version__
except Exception as e:  # noqa: BLE001
    info['flash_attn'] = None
try:
    import kivi_gemv; info['kivi_gemv'] = kivi_gemv.__file__
except Exception as e:  # noqa: BLE001
    info['kivi_gemv'] = repr(e)[:200]
print('[lc] ' + json.dumps(info), flush=True)

tok = AutoTokenizer.from_pretrained(MP[a.model], use_fast=True)
LENGTHS = [int(x) for x in a.lengths.split(',')]


def make_prompt(L):
    """Exactly L - new prompt tokens: head + KV pairs (needle at depth 0.5) + question. Deterministic (seed L)."""
    n_prompt = L - a.new
    rng = random.Random(L)
    U = lambda: str(uuid.UUID(int=rng.getrandbits(128)))  # noqa: E731
    head = tok('Below is a JSON object of key-value pairs. Each key and value is a UUID.\n{', add_special_tokens=True)['input_ids']
    needle_k, needle_v = U(), U()
    tail_txt = f'}}\nQuestion: what is the value of the key "{needle_k}"? Answer: the value is "'
    tail = tok(tail_txt, add_special_tokens=False)['input_ids']
    pair_ids, budget = [], n_prompt - len(head) - len(tail)
    needle = tok(f'"{needle_k}": "{needle_v}", ', add_special_tokens=False)['input_ids']
    total = 0
    while total < budget:
        p = tok(f'"{U()}": "{U()}", ', add_special_tokens=False)['input_ids']; pair_ids.append(p); total += len(p)
    mid = len(pair_ids) // 2
    pair_ids.insert(mid, needle)
    body = [t for p in pair_ids for t in p]
    # trim from the front of the body (whole pairs first, then tokens) so that the needle stays in place
    excess = len(head) + len(body) + len(tail) - n_prompt
    body = body[excess:]
    ids = head + body + tail
    assert len(ids) == n_prompt, (len(ids), n_prompt)
    return torch.tensor(ids, dtype=torch.long), needle_v


INP = a.inputs or a.out
os.makedirs(INP, exist_ok=True)
PROMPTS = {}
for L in LENGTHS:
    p = os.path.join(INP, f'prompt_{a.model}_{L}.pt')
    if os.path.exists(p):
        d = torch.load(p); PROMPTS[L] = (d['ids'], d['answer'])
    else:
        ids, ans = make_prompt(L); tmp = f'{p}.{os.getpid()}.tmp'
        torch.save(dict(ids=ids, answer=ans), tmp); os.replace(tmp, p); PROMPTS[L] = (ids, ans)  # atomic (jobs share --inputs)
info['prompt_sha'] = {L: hashlib.sha256(PROMPTS[L][0].numpy().tobytes()).hexdigest()[:16] for L in LENGTHS}

YARN_KW = {}
if a.model == 'qwen3' and a.yarn:
    # exec_6: model-card YaRN (factor --yarn over 32,768) on BOTH stacks, as from_pretrained config kwargs:
    # - 4.51.3 replaces factor by max_position_embeddings / original_max_position_embeddings (40,960 / 32,768 = 1.25 with the
    #   shipped config), so max_position_embeddings is set to 32,768 x yarn -> factor exactly yarn;
    # - 5.26: get_hfmodel's rope_scaling= kwarg replaces rope_parameters and drops rope_theta (TypeError None ** Tensor), so
    #   rope_parameters = the model's own (rope_theta) + the YaRN keys. CPU check: inv_freq bitwise equal, scale 1.1386 both.
    YARN_KW['max_position_embeddings'] = int(32768 * a.yarn)
    if TF5:
        from transformers import AutoConfig
        YARN_KW['rope_parameters'] = dict(AutoConfig.from_pretrained(MP[a.model]).rope_parameters, rope_type='yarn',
                                          factor=float(a.yarn), original_max_position_embeddings=32768)
    else:
        UF.ROPE_YARN = float(a.yarn)  # get_hfmodel -> rope_scaling = utils/func.rope_override (original 32,768 for qwen3)
t0 = time.time()
if TINY:
    from transformers import AutoConfig, AutoModelForCausalLM
    c = AutoConfig.from_pretrained(MP[a.model])
    c.num_hidden_layers = NBLK[a.model]; c.hidden_size = 128; c.intermediate_size = 256; c.num_attention_heads = 4
    c.num_key_value_heads = 2; c.head_dim = 128
    torch.manual_seed(0)
    M = AutoModelForCausalLM.from_config(c, attn_implementation='sdpa', torch_dtype=torch.float32); M.eval()
else:
    M = UF.get_hfmodel(MP[a.model], dtype=torch.bfloat16, device_map={'': 0}, attn_implementation=a.attn, **YARN_KW); M.eval()
info['load_s'] = time.time() - t0
info['attn_implementation'] = M.config._attn_implementation
info['rope_scaling'] = getattr(M.config, 'rope_scaling', None)
info['rope_parameters'] = str(getattr(M.config, 'rope_parameters', None))
info['rotary_attention_scaling'] = float(getattr(M.model.rotary_emb, 'attention_scaling', float('nan')))
info['weights_GiB'] = mem_alloc() / GiB
EOS = M.generation_config.eos_token_id; EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
print('[lc] model ' + json.dumps({k: info[k] for k in ('attn_implementation', 'rope_scaling', 'rotary_attention_scaling',
                                                       'weights_GiB', 'load_s')}, default=str), flush=True)
json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1, default=str)


def to_kivi(M, packing):
    from model.replace import replace_kv_cache
    if not hasattr(M.config, 'kivi_config'):
        replace_kv_cache(M, tok, method=['kivi', 'think'], n_block=NBLK[a.model], k_quant_scheme='channel',
                         v_quant_scheme='token', residual_length=128, packing=packing, quant_kv_output=False,
                         k_pruning_dim=0, v_pruning_dim=0, sink=8)
    kc = M.config.kivi_config
    n = NBLK[a.model]
    kc.k_bits = [2] * n; kc.v_bits = [2] * n; kc.k_group_size = [128] * n; kc.v_group_size = [128] * n
    kc.k_pruning_dim = [64] * n; kc.v_pruning_dim = [0] * n; kc.enable_think = True; kc.packing = packing
    M.config.quant_kv_output = False


def blog_reset():
    if TF5:
        ATT.reset_backend_log()


def blog():
    if TF5:
        return ATT.backend_log()
    return {f'{info["attn_implementation"]}(4.x)': None}


def step_stats(logits):
    lf = logits.float(); lp = torch.log_softmax(lf, -1)
    t2 = torch.topk(lf, 2, -1); tk = torch.topk(lp, a.topk, -1)
    return int(t2.indices[0]), float(lp[t2.indices[0]]), float(t2.values[0] - t2.values[1]), tk.indices.cpu().numpy().astype(np.int32), \
        tk.values.cpu().numpy().astype(np.float32)


def run_one(mode, style, L, force=None):
    ids, answer = PROMPTS[L]
    x = ids.view(1, -1).to(dev)
    r = dict(model=a.model, mode=mode, style=style, L=L, n_prompt=int(x.shape[1]), stack='tf5' if TF5 else 'tf4',
             gpu=info['gpu'], attn_implementation=info['attn_implementation'])
    gc.collect(); empty(); sync()
    base = mem_alloc()
    reset_peak()
    blog_reset(); t0 = time.time()
    cache = None
    if style in ('full', 'forced'):
        o = M(x, use_cache=True, logits_to_keep=1)
        cache = o.past_key_values; last = o.logits[0, -1]
    else:
        # first chunk = P mod chunk (or chunk), then full chunks: every stride chunk is a multiple of the KIVI group (128);
        # the packed cache asserts V stride tokens % v_group_size == 0 (exec_6: a trailing 1,984-token chunk failed)
        P = x.shape[1]; f = P % a.chunk or a.chunk
        r['chunks'] = [f] + [a.chunk] * ((P - f) // a.chunk)
        for s in [0] + list(range(f, P, a.chunk)):
            e = f if s == 0 else s + a.chunk
            o = M(x[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = o.past_key_values; last = o.logits[0, -1]
    sync()
    r.update(prefill_s=time.time() - t0, prefill_peak_GiB=mem_peak() / GiB, base_GiB=base / GiB,
             cache_type=type(cache).__name__, backend_prefill=blog())
    del o
    reset_peak(); blog_reset(); t1 = time.time()
    gen, lps, mgs, tki, tkv = [], [], [], [], []
    for step in range(a.new):
        t, lp, mg, ki, kv = step_stats(last)
        gen.append(t); lps.append(lp); mgs.append(mg); tki.append(ki); tkv.append(kv)
        if step == a.new - 1:
            break
        o = M(torch.tensor([[t if force is None else force[step]]], device=dev), past_key_values=cache, use_cache=True)
        cache = o.past_key_values; last = o.logits[0, -1]
    sync()
    text = tok.decode(gen, skip_special_tokens=True)
    r.update(decode_s=time.time() - t1, decode_peak_GiB=mem_peak() / GiB, backend_decode=blog(),
             gen_ids=gen, n_gen_until_eos=next((i + 1 for i, t in enumerate(gen) if t in EOS), len(gen)), text=text,
             answer=answer, exact=bool(answer in text), lp_chosen=lps, margin=mgs, forced=force is not None)
    r['math_calls'] = sum(v for k, v in {**r['backend_prefill'], **r['backend_decode']}.items()
                          if v and (k.endswith('|math') or k.endswith('|eager')))
    np.savez_compressed(os.path.join(a.out, f'top_{a.model}_{mode}_{style}_{L}.npz'), ids=np.stack(tki), lp=np.stack(tkv))
    del cache, o
    return r


ROWS = open(os.path.join(a.out, 'rows.jsonl'), 'a')
modes = a.modes.split(','); styles = a.styles.split(',')
FPGEN = {}  # L -> greedy ids of the fp run (teacher forcing of style 'forced': identical conditioning for JSD to FP16)
for mode in modes:
    if mode in ('fake', 'packed'):
        to_kivi(M, packing=(mode == 'packed'))
    for style in (['full'] if mode == 'fp' else styles):
        for L in LENGTHS:
            try:
                if style == 'forced' and L not in FPGEN:
                    raise RuntimeError('no fp run at this length to force')
                r = run_one(mode, style, L, force=FPGEN.get(L) if style == 'forced' else None); r['error'] = None
                if mode == 'fp':
                    FPGEN[L] = r['gen_ids']
            except Exception as e:  # noqa: BLE001  (OOM / policy error: recorded, next run)
                r = dict(model=a.model, mode=mode, style=style, L=L, stack='tf5' if TF5 else 'tf4', gpu=info['gpu'],
                         error=f'{type(e).__name__}: {str(e)[:600]}', peak_GiB=mem_peak() / GiB,
                         backend_partial=blog())
                gc.collect(); empty()
            ROWS.write(json.dumps(r, default=str) + '\n'); ROWS.flush()
            print('[lc] ' + json.dumps({k: r.get(k) for k in ('mode', 'style', 'L', 'error', 'prefill_s', 'prefill_peak_GiB',
                                                               'decode_s', 'decode_peak_GiB', 'exact', 'math_calls',
                                                               'backend_prefill', 'backend_decode')}, default=str), flush=True)
info['total_s'] = time.time() - t0
json.dump(info, open(os.path.join(a.out, 'info.json'), 'w'), indent=1, default=str)
print('[lc] DONE', flush=True)
