"""E-0098 exec_4 CPU test: seal98.quantize (the path A6 now uses) vs the repo's reference Viterbi (sealkv.trellis_ref).
(1) 2 calibration prompts (first 384 tokens of prompt + fp generation), real Qwen3.5-4B post-RoPE K / V of the first attention layer (layer 3), prepared exactly as the simulator's block-mean path (sink 128, then 16-token blocks, block mean removed, rotated, 2/std);
    K bits 2, 3, 4: symbols on evenly spaced 128-value rows, stored codes equal. (2) tiny random model: teacher-forced lp with the A6 spec, seal98 vs reference backend, bitwise."""
import os, sys, json, time, torch
import score98 as S8, seal98
torch.set_num_threads(int(os.environ.get('NT', '16'))); sys.path.insert(0, S8.SEALKV_REPO)
from sealkv import trellis_ref
from sealkv.rotation import rotate
from sealkv.codebook import load_codebook
NROW = int(os.environ.get('NROW', '192')); E98 = os.environ['E98']; res = dict(rows_per_cell=NROW, cells=[])
import transformers as T
tok = T.AutoTokenizer.from_pretrained(os.environ['M4B'])
rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')][:2]; its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
model = T.AutoModelForImageTextToText.from_pretrained(os.environ['M4B'], dtype=torch.bfloat16, low_cpu_mem_usage=True).eval().model.language_model
class Stop(Exception): pass
got = {}
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
prev = ALL_ATTENTION_FUNCTIONS['sdpa']
def cap(module, q, k, v, *a, **kw): got.update(layer=module.layer_idx, k=k, v=v); raise Stop
ALL_ATTENTION_FUNCTIONS['sdpa'] = cap; model.config._attn_implementation = 'sdpa'
cb = load_codebook()
for r in rows:
    pid = tok(tok.apply_chat_template([{'role': 'user', 'content': its[r['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    assert len(pid) == r['prompt_len']
    try:
        with torch.no_grad(): model(input_ids=torch.tensor([(pid + r['gen_ids'])[:384]]), use_cache=False)
    except Stop: pass
    for part in ('k', 'v'):
        x = got[part].to(torch.bfloat16).float()[:, :, 128:]; B, H, n, D = x.shape; bl = x.reshape(B, H, n // 16, 16, D)
        xn = rotate((bl - bl.mean(3, keepdim=True)).reshape(B, H, n, D), seed=0); xn = xn * (2.0 / xn.std(-1, keepdim=True, unbiased=False).clamp_min(1e-12))
        W = xn.reshape(-1, 128).to(torch.float16); idx = torch.linspace(0, len(W) - 1, NROW).long(); W = W[idx]
        for K in (2, 3, 4):
            seal98.STATS.update(rows=0, cuts=0, redo=0); t0 = time.time(); a = seal98.quantize(W, cb.to(torch.float16), K, 128); t1 = time.time()
            b = torch.cat([trellis_ref.quantize(W[i:i + 8], cb.to(torch.float16), K, 128) for i in range(0, len(W), 8)]); t2 = time.time()
            c = dict(prompt=r['id'], layer=got['layer'], part=part, K=K, rows=len(W), n_symbols=a.numel(), n_diff=int((a != b).sum()), cuts_per_row=seal98.STATS['cuts'] / seal98.STATS['rows'], redo=seal98.STATS['redo'], cuts_ref=1 << (10 - K), sec_seal98=t1 - t0, sec_ref=t2 - t1)
            res['cells'].append(c); print(c, flush=True)
ALL_ATTENTION_FUNCTIONS['sdpa'] = prev
del model
# rows built to hit exact cost ties (zeros, constants, 3-level and codebook-valued rows)
g_ = torch.Generator().manual_seed(1); cb16 = cb.to(torch.float16)
deg = torch.cat([torch.zeros(2, 128), torch.full((2, 128), 2.0), torch.randint(-1, 2, (24, 128), generator=g_) * 2.0, cb16.float()[torch.randint(0, 1024, (12, 128), generator=g_)]]).to(torch.float16)
for K in (2, 3, 4):
    a = seal98.quantize(deg, cb16, K, 128); b = torch.cat([trellis_ref.quantize(deg[i:i + 8], cb16, K, 128) for i in range(0, len(deg), 8)]); res[f'tiny_tie_rows_n_diff0_K{K}'] = int((a != b).sum()) == 0
    print('ties', K, len(deg), int((a != b).sum()), flush=True)
from transformers import AutoConfig
torch.manual_seed(0); c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 8; tc.layer_types = ['linear_attention'] * 3 + ['full_attention'] + ['linear_attention'] * 3 + ['full_attention']
tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
m = T.Qwen3_5ForCausalLM(tc).to(torch.bfloat16).eval()
for p in m.parameters(): p.data.normal_(0, 0.08)
ids = torch.randint(0, 300, (200,)).tolist()
for K, V in ((2, 4), (3, 3), (4, 2)):
    sp = {a: dict(kind='seal', K=K, V=V, T=64, sink=16, window=32, block=16) for a in (3, 7)}
    new = S8.lp_pass_cfg(m, ids, 70, sp); os.environ['SEAL98_BACKEND'] = 'repo'; ref = S8.lp_pass_cfg(m, ids, 70, sp); del os.environ['SEAL98_BACKEND']
    res[f'tiny_lp_bitwise_K{K}V{V}'] = bool(torch.equal(new, ref)); print(K, V, res[f'tiny_lp_bitwise_K{K}V{V}'], flush=True)
res['ok'] = all(c['n_diff'] == 0 for c in res['cells']) and all(v for k, v in res.items() if k.startswith('tiny_'))
json.dump(res, open(E98 + '/results/tests/seal98_exact_cpu.json', 'w'), indent=1); print('ok', res['ok'])
