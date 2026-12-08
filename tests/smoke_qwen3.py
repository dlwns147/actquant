"""Qwen3-8B port smoke test (2026-11-04; user: Qwen3-8B replaces Qwen2.5-7B, thinking mode for long generation).
    sbatch -J q3smoke -p A5000 --qos=normal --gres=gpu:1 -c 4 sbatch/actquant/awq_table.sh script tests/smoke_qwen3.py Qwen3-8B
Checks: (1) transformers >= 4.51 inside the container (awq_table.sh installs the 4.51.3 wheel for Qwen3-*),
(2) the KIVI / ThinK wrapper at 16 bits reproduces the plain model's logits (same chunked prefill as the objective:
stride 128, last 512), (3) the JSD to FP16 orders 4-bit < 2-bit < 2-bit + ThinK pruning, (4) thinking-mode generation
with a 4-bit KIVI cache closes its <think> block and answers, (5) the YaRN override uses the model card's 32768 base."""
import os, sys, time, torch, transformers
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print('transformers', transformers.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0), flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.replace import replace_kv_cache
import utils.func as uf

P = sys.argv[1] if len(sys.argv) > 1 else '/SSD/huggingface/Qwen/Qwen3-8B'   # another model = the harness-floor reference
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='flash_attention_2').eval()
n = m.config.num_hidden_layers
print(type(m).__name__, 'layers', n, 'kv heads', m.config.num_key_value_heads, 'head_dim', getattr(m.config, 'head_dim', m.config.hidden_size // m.config.num_attention_heads), flush=True)

text = open('PROJECT.md').read()
ids = tok(text, return_tensors='pt').input_ids[:, :4096].cuda()
LAST, STRIDE = 512, 128


@torch.no_grad()
def chunked_logits(model, cache=None):
    out = model(ids[:, :-LAST], use_cache=True, past_key_values=cache)
    pkv, L = out.past_key_values, []
    for s in range(ids.shape[1] - LAST, ids.shape[1], STRIDE):
        o = model(ids[:, s:s + STRIDE], use_cache=True, past_key_values=pkv); pkv = o.past_key_values; L.append(o.logits.float())
    return torch.cat(L, 1)[0]


def jsd(a, b):
    p, q = F.softmax(a, -1), F.softmax(b, -1); mm = (p + q) / 2
    return float((0.5 * (p * (p.clamp_min(1e-12) / mm.clamp_min(1e-12)).log()).sum(-1) + 0.5 * (q * (q.clamp_min(1e-12) / mm.clamp_min(1e-12)).log()).sum(-1)).mean())


ref = chunked_logits(m)
replace_kv_cache(m, tok, method=['kivi', 'think'], n_block=n, residual_length=128, sink=8)
kc = m.config.kivi_config


def setkv(kb, vb, gs=128, kp=0, vp=0):
    kc.k_bits, kc.v_bits, kc.k_group_size, kc.v_group_size = [kb] * n, [vb] * n, [gs] * n, [gs] * n
    kc.k_pruning_dim, kc.v_pruning_dim = [kp] * n, [vp] * n
    kc.enable_think = kp > 0 or vp > 0


res = {}
for name, a in (('16-bit', (16, 16)), ('4-bit', (4, 4)), ('2-bit', (2, 2)), ('2-bit + ThinK 32', (2, 2, 128, 32, 32))):
    setkv(*a); lg = chunked_logits(m); res[name] = jsd(ref, lg)
    print(f'{name:18s}: JSD to FP16 {res[name]:.5f}, max |logit diff| {float((lg - ref).abs().max()):.3f}, top-1 agreement {float((lg.argmax(-1) == ref.argmax(-1)).float().mean()):.3f}', flush=True)
ok = res['16-bit'] < 1e-3 and res['4-bit'] < res['2-bit'] < res['2-bit + ThinK 32']
print('KV ordering', 'OK' if ok else 'FAILED', flush=True)

setkv(4, 4)
msg = [{'role': 'user', 'content': 'A train leaves at 9:40 and arrives at 13:05. How many minutes is the trip? End with "Answer: <number>".'}]
prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **({'enable_thinking': True} if 'Qwen3' in P else {}))
x = tok(prompt, return_tensors='pt').to('cuda'); torch.manual_seed(0); t0 = time.time()
g = m.generate(**x, max_new_tokens=2048, do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
out = tok.decode(g[0, x.input_ids.shape[1]:], skip_special_tokens=False)
print(f'thinking generation, 4-bit KIVI: {g.shape[1] - x.input_ids.shape[1]} new tokens in {time.time() - t0:.0f} s, </think> closed: {"</think>" in out}', flush=True)
print('tail:', out[-400:].replace('\n', ' | '), flush=True)

uf.ROPE_YARN = 2.0
print('YaRN override:', uf.rope_override(m.config.max_position_embeddings, m.config.model_type), flush=True)
print('SMOKE', 'PASS' if ok and '</think>' in out and '205' in out.split('</think>')[-1] else 'CHECK', flush=True)
