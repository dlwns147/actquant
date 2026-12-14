"""E-0123 p2 known-answer test (ii): the rebuilt fp32 state from a zero start vs a direct fp32 recompute of the same window,
on the live engine with FULL-PRECISION KV (--kv NONE: bf16 cache, no quantization) and the vLLM fp32 state path.
For each of N requests, at the step where the request has T cached tokens (T = --at):
  rebuilt  = Harness.replay(prec='bf16')   (production path: bf16 activations, chunked fp32 recurrence, segments of SEG)
  ref      = Harness.replay(prec='fp32')   (reference: fp32 matmuls, token-by-token fp32 recurrence, full fp32 softmax over the same cache K / V)
  true     = the engine's own fp32 state slot (full history) and conv slot, read BEFORE anything is written
Prints per GDN layer: max abs / rel (Frobenius) error rebuilt-vs-ref, rebuilt-vs-true, ref-vs-true, conv tail error; summary lines KAT_II.
Also: unit check of the two GDN kernels on identical random inputs (isolates the recurrence from bf16 drift).
usage (cwd = experiment dir on the node, env121v-style env): python code/kat123.py --items items/dev123.json --n 3 --at 1200 --out kat"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); os.environ.setdefault('VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE', '0')
p = argparse.ArgumentParser()
p.add_argument('--items', required=True); p.add_argument('--n', type=int, default=3); p.add_argument('--at', type=int, default=1200)
p.add_argument('--win', type=int, default=512); p.add_argument('--seg', type=int, default=128); p.add_argument('--hg', type=int, default=8); p.add_argument('--out', default='kat')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--util', type=float, default=0.6)
a = p.parse_args()
os.environ['E111_LSTAR'] = '0'
import torch
import vllm111r, vllm121r
vllm121r.install('NONE', None, None)
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import rebuild123

# ------------------------------------------------------------------ kernel unit check (identical random inputs)
def kernel_unit():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as C, torch_recurrent_gated_delta_rule as R
    g_ = torch.Generator(device='cuda').manual_seed(1); T = 512
    q = torch.randn(1, T, 16, 128, device='cuda', generator=g_); k = torch.randn(1, T, 16, 128, device='cuda', generator=g_); v = torch.randn(1, T, 32, 128, device='cuda', generator=g_)
    g = -torch.rand(1, T, 32, device='cuda', generator=g_) * 0.1; beta = torch.rand(1, T, 32, device='cuda', generator=g_)
    o1, s1 = C(q, k, v, g=g, beta=beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o2, s2 = R(q, k, v, g=g, beta=beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
    # segmented chunk (SEG carry) vs one shot
    S = None
    for s0 in range(0, T, a.seg):
        _, S = C(q[:, s0:s0 + a.seg], k[:, s0:s0 + a.seg], v[:, s0:s0 + a.seg], g=g[:, s0:s0 + a.seg], beta=beta[:, s0:s0 + a.seg], initial_state=S, output_final_state=True, use_qk_l2norm_in_kernel=True)
    e = lambda x, y: (float((x - y).abs().max()), float((x - y).norm() / y.norm()))
    r = dict(chunk_vs_recurrent_state=e(s1, s2), seg_chunk_vs_recurrent_state=e(S, s2), chunk_vs_recurrent_out=e(o1, o2))
    print('KAT_II unit (max abs, rel):', json.dumps(r), flush=True); return r

R = dict(unit=kernel_unit(), reqs=[])
tok = AutoTokenizer.from_pretrained(a.model)
items = json.load(open(a.items))[:a.n]
jobs = []
for x in items:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
    jobs.append((f'k{x["idx"]}', ids, SamplingParams(temperature=1.0, top_p=0.95, top_k=20, max_tokens=a.at + 64, seed=64000 + int(x['idx']), skip_special_tokens=False, detokenize=False)))
MML = (max(len(j[1]) + j[2].max_tokens for j in jobs) + 16 + 1023) // 1024 * 1024
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=a.util, max_num_seqs=8, max_num_batched_tokens=MML, enable_prefix_caching=False,
          enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0}, attention_backend='TRITON_ATTN',
          compilation_config={'cudagraph_mode': 'PIECEWISE'}, async_scheduling=False)
H = rebuild123.Harness(llm, a.model, win=a.win, seg=a.seg, hg=a.hg)
eng = llm.llm_engine
for rid, ids, sp in jobs: eng.add_request(rid, TokensPrompt(prompt_token_ids=ids), sp)
byid = {rid: ids for rid, ids, sp in jobs}; done = set()

def err(x, y):
    d = (x.float() - y.float()); return dict(max_abs=float(d.abs().max()), rel=float(d.norm() / y.float().norm().clamp_min(1e-12)))

@torch.no_grad()
def test(rid, gen):
    ids = byid[rid] + list(gen); T = len(ids) - 1
    gs, ab = H.slots(rid)
    true = {}; trueconv = {}
    for i in range(H.NL):
        if H.types[i] != 'linear_attention': continue
        j = i - i // 4; ssm = H.layers[i][1].kv_cache[1]
        true[j] = ssm[gs[i]].transpose(-1, -2).float().clone()                  # vLLM [H, V, K] -> [H, K, V]
        trueconv[j] = H.conv_view(i)[gs[i]].clone()
    rb = H.replay(ids[:T], T, ab, 'bf16', keep_fp32=True, encode=False)
    rf = H.replay(ids[:T], T, ab, 'fp32', keep_fp32=True, encode=False)
    w0 = H.win; H.win = T                                                   # full-prefix replay (window = every cached token, zero start = the true start): the correctness control
    rfull = H.replay(ids[:T], T, ab, 'bf16', keep_fp32=True, encode=False); H.win = w0
    out = dict(rid=rid, T=T, win=rb['win'], peak_bytes_bf16_with_fp32_copies=rb['peak_bytes'], sec_bf16=round(rb['sec'], 3), sec_fp32_ref=round(rf['sec'], 3), layers={})
    for j in sorted(true):
        out['layers'][j] = dict(rebuilt_vs_ref=err(rb['fp32'][j], rf['fp32'][j]), rebuilt_vs_true=err(rb['fp32'][j], true[j]), ref_vs_true=err(rf['fp32'][j], true[j]),
                                conv_rebuilt_vs_true=err(rb['tails'][j], trueconv[j]), conv_ref_vs_true=err(rf['tails'][j], trueconv[j]),
                                full_vs_true=err(rfull['fp32'][j], true[j]), conv_full_vs_true=err(rfull['tails'][j], trueconv[j]))
    ls = out['layers']
    agg = lambda k, f: max(v[k][f] for v in ls.values())
    out['summary'] = dict(rebuilt_vs_ref_max_abs=agg('rebuilt_vs_ref', 'max_abs'), rebuilt_vs_ref_max_rel=agg('rebuilt_vs_ref', 'rel'),
                          rebuilt_vs_true_max_rel=agg('rebuilt_vs_true', 'rel'), ref_vs_true_max_rel=agg('ref_vs_true', 'rel'),
                          conv_rebuilt_vs_true_max_abs=agg('conv_rebuilt_vs_true', 'max_abs'), conv_ref_vs_true_max_abs=agg('conv_ref_vs_true', 'max_abs'),
                          full_window_vs_true_max_rel=agg('full_vs_true', 'rel'), full_window_vs_true_max_abs=agg('full_vs_true', 'max_abs'), conv_full_vs_true_max_abs=agg('conv_full_vs_true', 'max_abs'))
    print('KAT_II', rid, 'T', T, json.dumps(out['summary']), flush=True); R['reqs'].append(out)

seen = set(); t0 = time.time()
while len(seen) < len(jobs) and eng.has_unfinished_requests():
    for o in eng.step():
        n = len(o.outputs[0].token_ids)
        if o.request_id not in seen and len(byid[o.request_id]) + n == a.at + 1 and not o.finished:
            seen.add(o.request_id)
            try: test(o.request_id, o.outputs[0].token_ids)
            except Exception as e:
                import traceback; traceback.print_exc(); print('KAT_II ERROR', o.request_id, type(e).__name__, str(e)[:1500], flush=True)
                try: print('KAT_II DESCRIBE', H.describe(o.request_id), flush=True)
                except Exception as e2: print('KAT_II DESCRIBE failed', e2, flush=True)
    if time.time() - t0 > 1800: raise SystemExit('timeout')
os.makedirs(a.out, exist_ok=True); json.dump(R, open(f'{a.out}/kat_ii.json', 'w'), indent=1)
print('KAT_II done', flush=True)
