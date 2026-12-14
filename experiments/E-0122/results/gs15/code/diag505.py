"""E-0118 p3 (0): item mathtrain|prealgebra|505 at generated token 1, plan_ALL32 (s32_118 path) vs PK (vLLM fp32 path).
NOTE: vLLM keeps one state slot per request PER GDN layer group (3 groups: layers j % 3), so 505's slot is taken per layer.
Setup = run118's (sched PK at --mb 400, cap --cap, util 0.8, seed 64000 + idx + 0, smoke prompts), plus dump hooks (no change to any patched code):
  - outermost QwenGatedDeltaNetAttention._forward_core wrapper: layer j, metadata; 505's slot = the prefill row whose query length = P(505).
  - PK: right after the prefill call, vLLM's fp32 state of 505's slot per layer ('pre').
  - ALL32: outermost vllm111.gdn_prefill_encode wrapper: vLLM's fp32 state of 505's slot before the encode ('pre') and the s32 shadow row after
    the shadow copy ('shadow').
  - outermost fused_sigmoid_gating_delta_rule_update wrapper: for the first 3 decode calls per layer that contain 505's slot, the 505 row of
    q / k / v / a / b (inputs) and of the output, and the state after the step (PK: vLLM slot; ALL32: shadow row).
Variants: solo = [505]; second = [X, 505] added together (505 second in the batch); later = X added and stepped once, then 505 (mixed step).
X = the smoke item with the 2nd longest prompt.  usage: python diag505.py --arm PK|ALL32 --variant solo|second|later --out F.pt [--cap 48]"""
import argparse, json, os, sys
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['PK', 'ALL32']); p.add_argument('--variant', required=True)
p.add_argument('--out', required=True); p.add_argument('--cap', type=int, default=48); p.add_argument('--mb', type=float, default=400)
p.add_argument('--res', default='/SSD/actquant_rloop/E-0118/code/reservation.json'); p.add_argument('--items', default='items/screen118_6981_7001.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import sched118
SCH = sched118.Sched(json.load(open(a.res))['model'], 'PK', a.mb * 1e6)
os.environ['E111_PK'] = json.dumps(dict(bits=[8, 4, 2], T={str(l): SCH.T for l in range(8)}))
import vllm111 as V
import torch
LUT = torch.tensor([SCH.Bb(P) if SCH.Bb(P) >= 128 else 128 for P in range(2048)], dtype=torch.int64, device='cuda')
if a.arm == 'ALL32':
    import s32_118; kd = f'{os.path.dirname(a.out)}/e67_plan_ALL32'; os.makedirs(f'{kd}/results', exist_ok=True)
    s32_118.kernel_plan('plans/plan_ALL32.pt', f'{kd}/results/gga_plan.pt'); V.E67 = kd; s32_118.capture()
import vllm118; vllm118.install('PK' if a.arm == 'PK' else 'SPK', LUT)
if a.arm == 'ALL32': s32_118.install('plans/plan_ALL32.pt')
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
G = dict(j=None, md=None, slot={}, P=None, pre={}, shadow={}, dec={}, steps=0)
C = QG.QwenGatedDeltaNetAttention; ocore = C._forward_core
def core(self, *args, **kw):
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata; md = md.get(self.prefix) if isinstance(md, dict) else None
    if md is None: return ocore(self, *args, **kw)
    G['j'] = V._layer_j(self.prefix); G['md'] = md; j = G['j']
    if md.num_prefills > 0:
        pidx = md.prefill_state_indices.long(); ql = torch.diff(md.non_spec_query_start_loc)[md.num_decodes:md.num_decodes + pidx.shape[0]].long()
        hit = pidx[ql == G['P']]
        if hit.numel() == 1: G['slot'][j] = int(hit[0]); G.setdefault('prefill_info', {})[j] = dict(pidx=pidx.tolist(), ql=ql.tolist(), num_decodes=int(md.num_decodes))
    r = ocore(self, *args, **kw)
    if a.arm == 'PK' and md.num_prefills > 0 and j in G['slot'] and j not in G['pre']:
        G['pre'][j] = self.kv_cache[1][G['slot'][j]].detach().float().cpu().clone()
    return r
C._forward_core = core
if a.arm == 'ALL32':
    oenc = V.gdn_prefill_encode
    def enc(ssm_state, idx, j):
        s = G['slot'].get(j); has = s is not None and bool((idx.long() == s).any()) and j not in G['pre']
        if has: G['pre'][j] = ssm_state[s].detach().float().cpu().clone()
        r = oenc(ssm_state, idx, j)
        if has: G['shadow'][j] = s32_118.S['shadow'][j][int(s32_118.S['rowmap'][s])].detach().float().cpu().clone()
        return r
    V.gdn_prefill_encode = enc
ofsg = QG.fused_sigmoid_gating_delta_rule_update
def fsg(A_log, a, b, dt_bias, q, k, v, initial_state=None, inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None, num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, beta_scale=1.0, **kw):
    j = G['j']; s = G['slot'].get(j); N = q.shape[1]; rr = None
    if s is not None and ssm_state_indices is not None and len(G['dec'].get(j, [])) < 3:
        w = torch.nonzero(ssm_state_indices[:N].long() == s).flatten()
        if w.numel() == 1: rr = int(w[0])
    if rr is not None:
        ins = dict(q=q[0, rr].float().cpu().clone(), k=k[0, rr].float().cpu().clone(), v=v[0, rr].float().cpu().clone(), a=a[rr].float().cpu().clone(), b=b[rr].float().cpu().clone(),
                   N=N, row=rr, idx=ssm_state_indices[:N].tolist())
    o = ofsg(A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=initial_state, inplace_final_state=inplace_final_state, cu_seqlens=cu_seqlens,
             ssm_state_indices=ssm_state_indices, num_accepted_tokens=num_accepted_tokens, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, beta_scale=beta_scale, **kw)
    if rr is not None:
        ins['out'] = o[0][0, rr].float().cpu().clone()
        if a_.arm == 'PK': ins['post'] = initial_state[s].detach().float().cpu().clone()
        else: ins['post'] = s32_118.S['shadow'][j][int(s32_118.S['rowmap'][s])].detach().float().cpu().clone()
        G['dec'].setdefault(j, []).append(ins)
    return o
a_ = a
QG.fused_sigmoid_gating_delta_rule_update = fsg
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model); IM_END = tok.convert_tokens_to_ids('<|im_end|>')
X = json.load(open(a.items)); enc_ = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
L = sorted(((len(enc_(x)), x) for x in X), key=lambda t: -t[0]); x505 = next(x for _, x in L if x['id'] == 'mathtrain|prealgebra|505'); xo = L[1][1] if L[0][1] is x505 else L[0][1]
G['P'] = len(enc_(x505)); assert all(len(enc_(x)) != G['P'] for x in X if x is not x505)
sp = lambda x: SamplingParams(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, max_tokens=a.cap, seed=64000 + int(x['idx']), stop_token_ids=[IM_END], skip_special_tokens=False, detokenize=False)
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.8, max_num_seqs=32, max_num_batched_tokens=4096, enable_prefix_caching=False,
          enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
eng = llm.llm_engine; res = {}
if a.variant == 'solo': eng.add_request('r505', TokensPrompt(prompt_token_ids=enc_(x505)), sp(x505))
elif a.variant == 'second':
    eng.add_request('rX', TokensPrompt(prompt_token_ids=enc_(xo)), sp(xo)); eng.add_request('r505', TokensPrompt(prompt_token_ids=enc_(x505)), sp(x505))
elif a.variant == 'later':
    eng.add_request('rX', TokensPrompt(prompt_token_ids=enc_(xo)), sp(xo))
    for o in eng.step(): res[o.request_id] = list(o.outputs[0].token_ids)
    eng.add_request('r505', TokensPrompt(prompt_token_ids=enc_(x505)), sp(x505))
while eng.has_unfinished_requests():
    for o in eng.step(): res[o.request_id] = list(o.outputs[0].token_ids)
torch.save(dict(arm=a.arm, variant=a.variant, P505=G['P'], X=xo['id'], slot=G['slot'], tokens=res, pre=G['pre'], shadow=G['shadow'], dec=G['dec'],
                prefill_info=G.get('prefill_info', {}), s32=getattr(sys.modules.get('s32_118'), 'STATS', None)), a.out)
print('[diag505]', a.arm, a.variant, 'slot', G['slot'], 'X', xo['id'], {k: v[:8] for k, v in res.items()}, 'layers pre', len(G['pre']), 'dec', {j: len(v) for j, v in G['dec'].items()} if G['dec'] else 0, flush=True)
