"""E-0128 p43 (gs15 aqrl_main, cwd E-0128, vllm venv via env128g.sh, 1 GPU): bf16 Qwen3.5-4B GENERATED continuations of the 32 WikiText-2 calibration rows (p35/calib_wiki_ids.pt).
prompt = first 256 human tokens (raw, no chat template); continuation 1792 tokens (min_tokens = max_tokens so EOS cannot shorten it), T 1, top-p .95 (no top-k), seed 43000+row. bf16 weights, bf16 KV, fp32 state.
Writes p43/calib_wg_ids.pt [32,2048]."""
import torch, os
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; W = torch.load('p35/calib_wiki_ids.pt'); assert W.shape == (32, 2048); os.makedirs('p43', exist_ok=True)
llm = LLM(model=M, dtype='bfloat16', max_model_len=2304, gpu_memory_utilization=0.5, max_num_seqs=32, enable_prefix_caching=False, mamba_ssm_cache_dtype='float32', seed=0, enforce_eager=False)
ps = [TokensPrompt(prompt_token_ids=W[k, :256].tolist()) for k in range(32)]
sps = [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1792, min_tokens=1792, seed=43000 + k, detokenize=False) for k in range(32)]
outs = llm.generate(ps, sps)
rows = [W[k, :256].tolist() + list(o.outputs[0].token_ids) for k, o in enumerate(outs)]
assert all(len(r) == 2048 for r in rows), [len(r) for r in rows]
torch.save(torch.tensor(rows), 'p43/calib_wg_ids.pt'); print('ok', len(rows))
