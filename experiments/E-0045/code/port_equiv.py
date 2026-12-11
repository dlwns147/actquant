"""E-0045 port equivalence on CPU (fp32), run once per stack with IDENTICAL tiny-model weights:
  tf4cpu venv (torch 2.5.1 + transformers 4.51.3)  -> the 4.x path (model/replace_tf4.py via model/replace.py)
  tf5cpu venv (torch 2.11  + transformers 5.26.0)  -> the 5.x port (model/tf5)
Per architecture (qwen3, llama[llama3 rope]) it records logits of: FP (no cache), FP via the cache-free sdpa, and the KIVI fake
path with ThinK (K 16 dims) + sink 8 + Hadamard rotation + one head-granular layer, in four forward modes: prefill+answer chunk
(utils/eval prefill_prompt), stride 64 from 0, greedy generate 40 tokens (output_logits), and the cache-free quant_kv_output
forward. The first run (tf4) writes the weights; the second loads them.
  python port_equiv.py --stack tf4 --out <dir>"""
import argparse, json, os, sys, time
from types import SimpleNamespace

SEARCH = '/login2-data/leesangjun/SJ/actquant/search_tf5'
sys.path.insert(0, SEARCH)
ap = argparse.ArgumentParser(); ap.add_argument('--stack', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
os.environ.setdefault('KV_STRIDE_KEEP', '1')
import torch
import transformers
from transformers import Qwen3Config, LlamaConfig, AutoModelForCausalLM

torch.set_grad_enabled(False)
L, P_ANS, STRIDE, GEN_PROMPT, GEN_NEW = 300, 64, 64, 150, 40
N_LAYER = 3


def cfg(arch):
    common = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=N_LAYER, num_attention_heads=8,
                  num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if arch == 'qwen3':
        c = Qwen3Config(head_dim=64, rope_theta=1e6, **common)
    else:
        c = LlamaConfig(head_dim=32, rope_theta=5e5, **common,
                        rope_scaling=dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                          original_max_position_embeddings=512))
    c._attn_implementation = 'sdpa'
    return c


def build(arch):
    wpath = os.path.join(a.out, f'weights_{arch}.pt')
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg(arch), attn_implementation='sdpa', torch_dtype=torch.float32)
    if os.path.exists(wpath):
        sd = torch.load(wpath)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all('rotary' in k for k in missing), (missing, unexpected)
    else:
        torch.save(m.state_dict(), wpath)
    m.eval(); m.config.use_cache = False
    return m


def kivi(m, arch):
    from model.replace import replace_kv_cache
    replace_kv_cache(m, SimpleNamespace(eos_token_id=2), method=['kivi', 'think'], n_block=N_LAYER, residual_length=32,
                     sink=8, k_pruning_dim=0, v_pruning_dim=0)
    kc = m.config.kivi_config
    kc.k_bits = [2, [2, 4], 4]; kc.v_bits = [2, 3, [4, 2]]
    kc.k_group_size = [32, 32, 32]; kc.v_group_size = [32, 32, 32] if arch == 'qwen3' else [32, 16, 32]
    kc.k_pruning_dim = [16, 0, 16]; kc.v_pruning_dim = [0, 0, 0]; kc.enable_think = True
    return m


def logits_of(out):
    return out.logits.float()


def pkv(out):
    return out.past_key_values


res = {}
info = dict(stack=a.stack, transformers=transformers.__version__, torch=torch.__version__)
from model.kv_rotation import enable_kv_rotation
from model.head_bits import enable as hb_enable
enable_kv_rotation(parts='kv'); hb_enable()
for arch in ('qwen3', 'llama'):
    torch.manual_seed(1)
    ids = torch.randint(3, 512, (1, L))
    m = build(arch)
    if arch == 'llama':
        res[f'{arch}/inv_freq'] = m.model.rotary_emb.inv_freq.clone()
    res[f'{arch}/fp'] = logits_of(m(ids, use_cache=False))
    m = kivi(m, arch)
    t0 = time.time()
    # (1) prefill + answer chunk (utils/eval.py prefill_prompt mode)
    o1 = m(ids[:, :L - P_ANS], use_cache=True); o2 = m(ids[:, L - P_ANS:], past_key_values=pkv(o1), use_cache=True)
    res[f'{arch}/prefill_answer'] = torch.cat([logits_of(o1), logits_of(o2)], 1)
    # (2) stride 64 from 0
    chunks, cache = [], None
    for s in range(0, L, STRIDE):
        o = m(ids[:, s:s + STRIDE], past_key_values=cache, use_cache=True); chunks.append(logits_of(o)); cache = pkv(o)
    res[f'{arch}/stride'] = torch.cat(chunks, 1)
    info[f'{arch}/cache_type'] = type(cache).__name__
    # (3) greedy generation (prefill + decode + lazy_update)
    g = m.generate(ids[:, :GEN_PROMPT], attention_mask=torch.ones(1, GEN_PROMPT, dtype=torch.long), max_new_tokens=GEN_NEW,
                   min_new_tokens=GEN_NEW, do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                   pad_token_id=0, eos_token_id=None, return_dict_in_generate=True, output_logits=True)
    res[f'{arch}/gen_seq'] = g.sequences[0, GEN_PROMPT:].clone()
    res[f'{arch}/gen_logits'] = torch.stack([x[0].float() for x in g.logits])
    # (4) cache-free fake quant (quant_kv_output)
    m.config.quant_kv_output = True
    res[f'{arch}/qkv_output'] = logits_of(m(ids, use_cache=False))
    m.config.quant_kv_output = False
    info[f'{arch}/seconds'] = time.time() - t0
torch.save(res, os.path.join(a.out, f'{a.stack}.pt'))
json.dump(info, open(os.path.join(a.out, f'{a.stack}.json'), 'w'), indent=1)
print(json.dumps(info))
