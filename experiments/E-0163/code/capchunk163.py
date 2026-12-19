"""E-0163 p2 step 2 capture: the REAL chunked prompt path of vLLM (enable_chunked_prefill, long_prefill_token_threshold=128 -> pieces of 128 tokens) on ZebraLogic prompts of >= 600 tokens.
Per GDN layer j and item: every prompt-piece call of the FLA chunk kernel (q, k, v, g, beta, kwargs; the state vLLM carries is NOT stored: the test carries its own) + the decode inputs exactly as cap159.
usage: python capchunk163.py out.pt n_items n_decode_steps"""
import sys, json, os, torch
out, NI, NT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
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
        r = REC.setdefault(j, dict(A_log=A_log.float().cpu(), dt_bias=dt_bias.float().cpu(), pieces=[], a=[], b=[], q=[], k=[], v=[]))
        r['a'].append(a[0].clone().cpu()); r['b'].append(b[0].clone().cpu()); r['q'].append(q[0, 0].clone().cpu()); r['k'].append(k[0, 0].clone().cpu()); r['v'].append(v[0, 0].clone().cpu())
    return ofs(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state, cu_seqlens=cu_seqlens,
               ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
class Rec:
    def __init__(self, orig, j): self.orig, self.j = orig, j
    def __call__(self, q, k, v, g, beta, initial_state, output_final_state, cu_seqlens=None, use_qk_l2norm_in_kernel=False, **kw):
        if ON[0]:
            r = REC.setdefault(self.j, dict(pieces=[], a=[], b=[], q=[], k=[], v=[]))
            r['pieces'].append(dict(q=q.cpu(), k=k.cpu(), v=v.cpu(), g=g.cpu(), beta=beta.cpu(), l2=bool(use_qk_l2norm_in_kernel), cu=None if cu_seqlens is None else cu_seqlens.cpu(), has_init=initial_state is not None,
                                    init_nonzero=None if initial_state is None else bool(initial_state.abs().amax() > 0), kw=sorted(kw)))
        return self.orig(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state, output_final_state=output_final_state, cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
QG.fused_sigmoid_gating_delta_rule_update = fsg; C._forward_core = core
items = json.load(open('/SSD/actquant_rloop/E-0156/items/zebra120.json'))
tok = AutoTokenizer.from_pretrained(MODEL)
llm = LLM(model=MODEL, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.4, max_num_seqs=1, max_num_batched_tokens=128, enable_prefix_caching=False, enable_chunked_prefill=True, long_prefill_token_threshold=128,
          mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', enforce_eager=True, async_scheduling=False, additional_config={'gdn_prefill_backend': 'triton'})
n = 0
def patch(m):
    global n
    for mod in m.modules():
        if isinstance(mod, C):
            i = int(mod.prefix.split('layers.')[1].split('.')[0]); object.__setattr__(mod, 'chunk_gated_delta_rule', Rec(mod.chunk_gated_delta_rule, i - i // 4)); n += 1
    return n
r = llm.apply_model(patch)
print('patched', r, flush=True)
res = []; ids_l = []
for it in items:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': it['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    if len(ids) < 600: continue
    REC.clear(); ON[0] = True
    llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=NT, seed=0, ignore_eos=True))
    ON[0] = False
    print('item', it['idx'], 'prompt', len(ids), 'pieces L0', [p['q'].shape[1] for p in REC[0]['pieces']], 'decode steps', len(REC[0]['a']), flush=True)
    res.append({j: dict(r_, pieces=r_['pieces'], a=torch.stack(r_['a']), b=torch.stack(r_['b']), q=torch.stack(r_['q']), k=torch.stack(r_['k']), v=torch.stack(r_['v'])) for j, r_ in REC.items()}); ids_l.append((it['idx'], len(ids)))
    if len(res) == NI: break
torch.save(dict(items=ids_l, layers=res), out); print('saved', out, flush=True)
