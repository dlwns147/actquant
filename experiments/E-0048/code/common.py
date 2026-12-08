"""E-0048 shared harness: model load / KIVI conversion (tf5 path; Qwen2.5 converted here), configurations, prompts."""
import hashlib, json, os, random, sys, uuid

SEARCH = os.environ.get('E48_SEARCH', '/NAS/SJ/actquant/search_tf5')
os.chdir(SEARCH)
sys.path.insert(0, SEARCH)
import torch  # noqa: E402
import transformers  # noqa: E402

assert int(transformers.__version__.split('.')[0]) >= 5, 'E-0048 runs on the transformers-5 stack (search_tf5 model/tf5)'
import model.tf5 as MT5  # noqa: E402,F401  (installs the 4.51.3 sdpa under 'sdpa')
import model.tf5.attention as ATT  # noqa: E402
import model.tf5.kivi_packed as KP  # noqa: E402
import utils.func as UF  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)

EXP = '/NAS/SJ/actquant/rloop/experiments/E-0048'
ROOTS = [os.environ.get('E48_HF', '/SSD/huggingface'), '/SSD/actquant_rloop/models']
MODELS = {'qwen25': 'Qwen/Qwen2.5-7B-Instruct', 'qwen3': 'Qwen/Qwen3-8B', 'llama': 'meta-llama/Llama-3.1-8B-Instruct'}
WIKI_ARROW = '/SSD/hf_home/datasets/wikitext/wikitext-2-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-test.arrow'
K_PRUNE = 32  # ThinK: K channels pruned per kv head (of 128); V channels are not pruned


def model_path(m):
    for r in ROOTS:
        p = os.path.join(r, MODELS[m])
        if os.path.exists(os.path.join(p, 'config.json')):
            return p
    raise FileNotFoundError(MODELS[m])


def load(m):
    p = model_path(m)
    M = UF.get_hfmodel(p, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa', use_kernels=False)
    M.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(p, use_fast=True)
    return M, tok, p


def convert(M, tok, m):
    """model.tf5.replace.replace_kv_cache for qwen3 / llama; the same body for Qwen2 (not ported by E-0045: llama-style
    attention forward without q/k norm; q/k/v biases live inside the projections)."""
    n = M.config.num_hidden_layers
    if m in ('qwen3', 'llama'):
        from model.tf5.replace import replace_kv_cache
        replace_kv_cache(M, tok, method=['kivi', 'think'], n_block=n, k_quant_scheme='channel', v_quant_scheme='token',
                         residual_length=128, packing=False, quant_kv_output=False, k_pruning_dim=0, v_pruning_dim=0,
                         sink=0)
    else:
        from model.KIVICache import KIVICacheConfig
        from model.tf5.attention import replace_attention_forward
        from model.tf5.convert import wrap_model_forward, install_generation
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        M.config.kivi_config = KIVICacheConfig(k_bits=[16] * n, v_bits=[16] * n, k_group_size=[0] * n,
                                               v_group_size=[0] * n, k_quant_scheme='channel', v_quant_scheme='token',
                                               residual_length=128, packing=False, sink=0)
        M.config.kv_method = ['kivi', 'think']
        M.config.kivi_config.enable_think = True
        M.config.kivi_config.k_pruning_dim = [0] * n
        M.config.kivi_config.v_pruning_dim = [0] * n
        wrap_model_forward(M.model)
        for layer in M.model.layers:
            replace_attention_forward(layer.self_attn, apply_rotary_pos_emb, qk_norm=False, pass_sliding_window=False)
        install_generation(M)
        M.config.quant_kv_output = False
        M.config.cache_implementation = None
        M.generation_config.cache_implementation = None
        M.generation_config.pad_token_id = tok.eos_token_id
    return M


CONFIGS = [f'b{b}_g{g}_s{s}_t{t}' for b in (2, 4) for g in (32, 128) for s in (0, 8) for t in (0, 1)]


def parse_cfg(c):
    b, g, s, t = c.split('_')
    return dict(bits=int(b[1:]), group=int(g[1:]), sink=int(s[1:]), think=int(t[1:]))


def set_cfg(M, c, arm):
    """arm: fake (KIVIFakeCache + SDPA decode), old (KIVIDynamicCache + kivi_gemv, as before E-0048), new (E-0048)."""
    d = parse_cfg(c)
    kc = M.config.kivi_config
    n = M.config.num_hidden_layers
    kc.k_bits = [d['bits']] * n; kc.v_bits = [d['bits']] * n
    kc.k_group_size = [d['group']] * n; kc.v_group_size = [d['group']] * n
    kc.residual_length = 128
    kc.sink = d['sink']
    kc.enable_think = bool(d['think'])
    kc.k_pruning_dim = [K_PRUNE if d['think'] else 0] * n; kc.v_pruning_dim = [0] * n
    kc.packing = arm in ('old', 'new')
    if arm == 'new':
        KP.install()
    else:
        KP.uninstall()
    M.config.quant_kv_output = False
    return d


def make_cache(M, arm):
    from model.tf5.caches import TF5KIVIFakeCache, TF5KIVIDynamicCache
    kc = M.config.kivi_config
    return {'fake': TF5KIVIFakeCache, 'old': TF5KIVIDynamicCache, 'new': KP.PackedKIVICache}[arm](kc)


# ---------------------------------------------------------------------------------------------------------------- prompts
def wiki_text():
    import pyarrow as pa
    with pa.memory_map(WIKI_ARROW, 'r') as src:
        try:
            tab = pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            tab = pa.ipc.open_file(src).read_all()
    return '\n\n'.join(tab.column('text').to_pylist())


def json_kv_prompt(tok, L, seed):
    rng = random.Random(1000 + seed * 7919 + L)
    U = lambda: str(uuid.UUID(int=rng.getrandbits(128)))  # noqa: E731
    head = tok('Below is a JSON object of key-value pairs. Each key and value is a UUID.\n{', add_special_tokens=True)['input_ids']
    nk, nv = U(), U()
    tail = tok(f'}}\nQuestion: what is the value of the key "{nk}"? Answer: the value is "', add_special_tokens=False)['input_ids']
    needle = tok(f'"{nk}": "{nv}", ', add_special_tokens=False)['input_ids']
    pairs, total, budget = [], 0, L - len(head) - len(tail)
    while total < budget:
        p = tok(f'"{U()}": "{U()}", ', add_special_tokens=False)['input_ids']; pairs.append(p); total += len(p)
    depth = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.5][seed % 8]
    pairs.insert(int(len(pairs) * depth), needle)
    body = [t for p in pairs for t in p]
    body = body[len(head) + len(body) + len(tail) - L:]
    ids = head + body + tail
    assert len(ids) == L
    return ids, nv


def prompts(tok, m, lengths, n_per_cell, cache_dir):
    """n_per_cell prompts per (task in wikitext2, json_kv) x length; ids cached in cache_dir (identical across jobs)."""
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f'prompts_{m}_{"-".join(map(str, lengths))}_{n_per_cell}.json')
    if os.path.exists(f):
        return json.load(open(f))
    out = []
    wiki = tok(wiki_text(), add_special_tokens=False)['input_ids']
    for L in lengths:
        stride = max(L, (len(wiki) - L) // max(1, n_per_cell))
        for i in range(n_per_cell):
            s = (i * stride) % max(1, len(wiki) - L)
            ids = ([tok.bos_token_id] if tok.bos_token_id is not None and m == 'llama' else []) + wiki[s:s + L]
            ids = ids[:L]
            out.append(dict(unit=f'wikitext2_L{L}_{i}', task='wikitext2', L=L, ids=ids, answer=None))
        for i in range(n_per_cell):
            ids, ans = json_kv_prompt(tok, L, i)
            out.append(dict(unit=f'json_kv_L{L}_{i}', task='json_kv', L=L, ids=ids, answer=ans))
    for o in out:
        o['sha'] = hashlib.sha256(json.dumps(o['ids']).encode()).hexdigest()[:12]
    tmp = f + f'.{os.getpid()}.tmp'
    json.dump(out, open(tmp, 'w')); os.replace(tmp, f)
    return out


def env_info(M=None):
    d = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0), cap=list(torch.cuda.get_device_capability(0)), tf5_attn=MT5.ATTN,
             host=os.uname().nodename, slurm=os.environ.get('SLURM_JOB_ID'), gs15=os.environ.get('GS15_GPUS'))
    if M is not None:
        d['attn_implementation'] = M.config._attn_implementation
    return d
