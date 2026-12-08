"""utils/longgen.py end-to-end smoke + decode-speed probe (2026-11-04).
    sbatch -J lgsmoke -p A5000 --qos=normal --gres=gpu:1 -c 4 sbatch/actquant/awq_table.sh script tests/smoke_longgen.py Qwen3-8B
Qwen3-8B with a 4-bit KIVI cache (residual 128, sink 8): 2 AIME 2024 problems x k=4 thinking samples (cap 8192) and 2 LongProc
path_traversal_0.5k items. Prints scores, truncation, generated tokens and tokens/s at batch k (sets the benchmark size)."""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.system('pip install -q --no-deps /NAS/SJ/wheels/mathverify/math_verify-0.9.0-py3-none-any.whl '
          '/NAS/SJ/wheels/mathverify/latex2sympy2_extended-1.11.0-py3-none-any.whl /NAS/SJ/wheels/mathverify/antlr4_python3_runtime-4.13.2-py3-none-any.whl')
from transformers import AutoTokenizer, AutoModelForCausalLM
from model.replace import replace_kv_cache
from utils.longgen import pred_longgen

P = '/SSD/huggingface/Qwen/Qwen3-8B'
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='flash_attention_2').eval()
n = m.config.num_hidden_layers
replace_kv_cache(m, tok, method=['kivi', 'think'], n_block=n, residual_length=128, sink=8)
kc = m.config.kivi_config
kc.k_bits, kc.v_bits, kc.k_group_size, kc.v_group_size = [4] * n, [4] * n, [128] * n, [128] * n
kc.k_pruning_dim, kc.v_pruning_dim, kc.enable_think = [0] * n, [0] * n, False
out = '/NAS/SJ/actquant/search/save/longgen_smoke'
t0 = time.time()
s = pred_longgen(m, tok, out, sets=['aime24'], max_new_tokens=8192, n_per_set=2, k=4, seed=0)
dt = time.time() - t0; ntok = s['aime24_gen_tokens'] * 8
print(f'aime24 smoke: {s} | {ntok:.0f} tokens in {dt:.0f} s = {ntok / dt:.0f} tok/s at batch 4', flush=True)
t0 = time.time()
s2 = pred_longgen(m, tok, out, sets=['lp:path_traversal_0.5k'], n_per_set=2, seed=0)
print(f'longproc smoke: {s2} | {time.time() - t0:.0f} s', flush=True)
