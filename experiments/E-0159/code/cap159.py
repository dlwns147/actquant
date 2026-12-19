"""E-0159 p1 step 2 capture: real GDN decode inputs from plain vLLM (fp32 state, no state quantisation), one request at a time.
For each GDN layer j (0..23) and each of NI items: prompt-end fp32 state S0 [H,V,K] (the slot right before the first decode call), then per decode step
a [H], b [H] (raw gate inputs), q, k [HK,K], v [H,V] (bf16, exactly as handed to vLLM's decode kernel), A_log, dt_bias.
usage: python cap159.py <out.pt> <n_items> <n_tokens> [item_offset]"""
import sys, json, os, torch
out, NI, NT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); OFF = int(sys.argv[4]) if len(sys.argv) > 4 else 0
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
MODEL = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
C = QG.QwenGatedDeltaNetAttention; ofs = QG.fused_sigmoid_gating_delta_rule_update; ofc = C._forward_core
CUR = [None]; REC = {}; ON = [False]
def core(self, mixed_qkv, b, a, core_attn_out):
    i = int(self.prefix.split('layers.')[1].split('.')[0]); CUR[0] = i - i // 4
    try: return ofc(self, mixed_qkv, b, a, core_attn_out)
    finally: CUR[0] = None
def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None, num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
    j = CUR[0]
    if ON[0] and j is not None and q.shape[1] == 1 and num_accepted_tokens is None:
        assert use_qk_l2norm_in_kernel and float(beta_scale) == 1.0
        r = REC.setdefault(j, dict(A_log=A_log.float().cpu(), dt_bias=dt_bias.float().cpu(), S0=None, a=[], b=[], q=[], k=[], v=[]))
        if r['S0'] is None: r['S0'] = initial_state[int(ssm_state_indices[0])].clone().cpu()
        r['a'].append(a[0].clone()); r['b'].append(b[0].clone()); r['q'].append(q[0, 0].clone()); r['k'].append(k[0, 0].clone()); r['v'].append(v[0, 0].clone())
    return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state, cu_seqlens=cu_seqlens,
               ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
QG.fused_sigmoid_gating_delta_rule_update = fsg; C._forward_core = core
items = json.load(open('/SSD/actquant_rloop/E-0156/items/math120.json'))[OFF:OFF + NI]
tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.4, max_num_seqs=2, max_num_batched_tokens=4096, enable_prefix_caching=False, enable_chunked_prefill=False,
          mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', enforce_eager=True, async_scheduling=False)
res = []
for it in items:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': it['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    REC.clear(); ON[0] = True
    o = llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=NT, seed=0, ignore_eos=True))
    ON[0] = False
    n = len(REC[0]['a']); print('item', it['idx'], 'prompt', len(ids), 'decode steps captured', n, flush=True)
    res.append({j: dict(A_log=r['A_log'], dt_bias=r['dt_bias'], S0=r['S0'], a=torch.stack(r['a']).cpu(), b=torch.stack(r['b']).cpu(), q=torch.stack(r['q']).cpu(), k=torch.stack(r['k']).cpu(), v=torch.stack(r['v']).cpu()) for j, r in REC.items()})
torch.save(dict(items=[it['idx'] for it in items], layers=res), out); print('saved', out, flush=True)
