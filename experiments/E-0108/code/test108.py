"""E-0108 exec_1 codec-oracle test for the long-prompt RULER path (copy of E-0098 test98v.py; changes: RULER items (E-0106 ru_mk3@8k, 2 items, ~8K-token
prompts, tasks99 template), the whole prompt in one step (enable_chunked_prefill False, max_num_batched_tokens = max_model_len, as run108), greedy with
min_tokens = cap, KV values dumped for every 8th group only (all groups' ids are recorded: blk0 = the request's first block id, so duplicates and
the t_pack set can be checked per request and layer). Part 2 = oracle108.py (tf5 env).
Original header: E-0098 exec_17 oracle test, part 1 (vLLM venv): run 2 items of short200 through vllm98 (arm K2 = KV2 or S5 = KV4 + S2_GGA_PW) with dump
hooks, write <out>/dump_<arm>.pt; part 2 (oracle98v.py, tf5 env) compares the dumped values with the project's codec functions.
KV dump: at every kv_fq call (pre / post), for each request (host sync; test only) the groups the t_pack rule says are due are recomputed in
Python from query_start_loc / seq_lens; their raw rotated bf16 K / V are copied BEFORE the kernel and the stored values AFTER it.
State dump (S5): for GDN layers 0 / 11 / 23 at decode calls 1, 2, 3, 64, 300, 700: the fused kernel in CHECK mode (XO = pre-encode O',
XS = S_out, AP = A p_j, PK = beta k), the decoded new codes (state98f._dec), the new queue and the old queue; at the prompt end: the
prompt-end state and the decoded store.
usage: python test98v.py --arm K2|S5 --out <dir> [--cap 1024]"""
import argparse, os, sys
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--cap', type=int, default=320); p.add_argument('--cell', default='ru_mk3@8k'); p.add_argument('--n', type=int, default=2)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); a = p.parse_args()
import torch, json
import vllm98 as V
V.install(a.arm)
DUMP = dict(kv=[], kvg=[], st=[], pre=[], arm=a.arm, cell=a.cell, kv_bits=V.CFG['kv_bits'], state=V.CFG['state'])
LIVE = dict(on=False)

# ---------------------------------------------------------------- KV
okv = V.kv_fq
def kv_fq(impl, kv_cache, md, mode, nkv, D):
    if not LIVE['on']: return okv(impl, kv_cache, md, mode, nkv, D)
    K, Vv = V.kv_views(impl, kv_cache, nkv, D); BS = K.shape[1]; G = V.KVG
    qsl = md.query_start_loc.tolist(); sl = md.seq_lens.tolist(); bt = md.block_table
    due = []
    for r in range(len(sl)):
        ql = qsl[r + 1] - qsl[r]; e = sl[r]; s = e - ql
        if mode == 0 and ql == 1 and s >= 2 * G and s % G == 0: gs = [s // G - 2]
        elif mode == 1 and ql > 1: gs = [g for g in range(0, (e - 1) // G - 1) if not (s > 0 and (g + 2) * G <= s - 1)]
        else: gs = []
        b0 = int(bt[r, 0])
        for g in gs:
            DUMP['kvg'].append((id(impl) % 100000, b0, g, mode, e, s))
            if g % 8: continue
            t = torch.arange(g * G, g * G + G, device=K.device); blk = bt[r, t // BS].long(); off = t % BS
            due.append((r, g, e, s, blk, off, K[blk, off].clone(), Vv[blk, off].clone()))
    okv(impl, kv_cache, md, mode, nkv, D)
    for r, g, e, s, blk, off, k0, v0 in due:
        DUMP['kv'].append(dict(layer=id(impl) % 100000, mode=mode, r=r, g=g, e=e, s=s, k_raw=k0.cpu(), v_raw=v0.cpu(), k_st=K[blk, off].cpu(), v_st=Vv[blk, off].cpu()))
V.kv_fq = kv_fq

# ---------------------------------------------------------------- state
CALLS = {}
ogd = V.gdn_decode
def gdn_decode(q, k, v, g, beta, idx, j):
    st = V.ST['store']
    n = CALLS[j] = CALLS.get(j, 0) + 1
    if not LIVE['on'] or st.kind != 'S2_GGA_PW' or j not in (0, 11, 23) or n not in (1, 2, 3, 64, 300, 700):
        return ogd(q, k, v, g, beta, idx, j)
    import gdn98k as GK
    SF = st.SF; L = st.L[j]; N, Hk, DK = k.shape; Hh, DV = v.shape[1], v.shape[2]
    d = st.layer(j, V.ST['ssm'][j], Hh); ix = idx.long()
    old = {nm: t.index_select(0, ix).clone() for nm, t in d.items()}
    qc = q.reshape(N * Hk, DK).contiguous(); kc = k.reshape(N * Hk, DK).contiguous(); vc = v.reshape(N * Hh, DV).contiguous()
    gc = g.reshape(-1).contiguous(); bc = beta.reshape(-1).contiguous(); o = torch.empty(N * Hh, DV, dtype=v.dtype, device=v.device)
    sub = {nm: t.clone() for nm, t in old.items()}; qa = (sub['qp'], sub['qps'], sub['qv'], sub['qvs']); nbk = DV // 32
    XO = torch.zeros(N * Hh, DK, DV, device=v.device); XS = torch.zeros_like(XO)
    AP = torch.zeros(N, SF.M_PW, Hh, DK, device=v.device); PK = torch.zeros(N, Hh, DK, device=v.device)
    ps = torch.zeros(N * Hh, nbk, DK, device=v.device); qn = torch.zeros(N * Hh, SF.M_PW, DK, dtype=torch.uint8, device=v.device); qns = torch.zeros(N * Hh, SF.M_PW, device=v.device)
    GK._p1[(N * Hh, nbk)](qc, kc, vc, gc, bc, o, L.meta, sub['codes'], sub['aux'], L.NB, L.NA, *qa, XO, ps, qn, qns, XS, AP, PK, DK ** -0.5,
                          H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=SF.M_PW, L2=True, CHECK=True, CB=32, num_warps=4, enable_fp_fusion=False)
    GK._p2[(N * Hh, nbk)](kc, vc, bc, L.meta, L.w, sub['codes'], sub['aux'], L.NB, L.NA, *qa, XO, ps, qn, qns,
                          H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=SF.M_PW, L2=True, CB=32, num_warps=4, enable_fp_fusion=False)
    for nm, t in sub.items(): d[nm].index_copy_(0, ix, t)
    O_dec, _ = V.decode_store(j, idx)
    DUMP['st'].append(dict(j=j, call=n, plan_key=st.keys[j], XO=XO.view(N, Hh, DK, DV).cpu(), XS=XS.view(N, Hh, DK, DV).cpu(), AP=AP.cpu(), PK=PK.cpu(), v=vc.view(N, Hh, DV).float().cpu(),
                           O_dec=O_dec.cpu(), qp=sub['qp'].cpu(), qps=sub['qps'].cpu(), qv=sub['qv'].cpu(), qvs=sub['qvs'].cpu(),
                           qv_old=old['qv'].cpu(), qvs_old=old['qvs'].cpu(), bits=L.meta[:, 0].cpu()))
    return o.view(N, Hh, DV)
V.gdn_decode = gdn_decode
ope = V.gdn_prefill_encode
def gdn_prefill_encode(ssm_state, idx, j):
    x = ssm_state.index_select(0, idx.long()).float().transpose(-1, -2).contiguous() if LIVE['on'] and j in (0, 11, 23) else None
    ope(ssm_state, idx, j)
    if x is not None and V.ST['store'].kind != 'BF16':
        O_dec, L_dec = V.decode_store(j, idx)
        DUMP['pre'].append(dict(j=j, plan_key=V.ST['store'].keys[j], x=x.cpu(), O_dec=O_dec.cpu(), L_dec=L_dec.cpu()))
V.gdn_prefill_encode = gdn_prefill_encode

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
import tasks_tmpl
its = json.load(open(f'/SSD/actquant_rloop/work/rloop/experiments/E-0106/results/raw/items/{a.cell}.json'))[:a.n]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
ids = [tok(tasks_tmpl.template(tok, x), add_special_tokens=False).input_ids for x in its]
MML = (max(map(len, ids)) + a.cap + 16 + 1023) // 1024 * 1024
llm = LLM(model=a.model, dtype='bfloat16', max_model_len=MML, gpu_memory_utilization=0.5, max_num_seqs=8, enable_prefix_caching=False, max_num_batched_tokens=MML,
          enable_chunked_prefill=False, mamba_ssm_cache_dtype='float32', seed=0, limit_mm_per_prompt={'image': 0, 'video': 0},
          attention_backend='TRITON_ATTN', compilation_config={'cudagraph_mode': 'PIECEWISE'})
LIVE['on'] = True; CALLS.clear()
outs = llm.generate([TokensPrompt(prompt_token_ids=i) for i in ids], [SamplingParams(temperature=0.0, max_tokens=a.cap, min_tokens=a.cap) for x in its], use_tqdm=False)
LIVE['on'] = False
DUMP['prompt_lens'] = [len(i) for i in ids]; DUMP['n_tokens'] = [len(o.outputs[0].token_ids) for o in outs]; DUMP['stats'] = dict(V.STATS)
os.makedirs(a.out, exist_ok=True); torch.save(DUMP, f'{a.out}/dump_{a.arm}.pt')
print(f'[test108] {a.arm}: kv records {len(DUMP["kv"])}, state records {len(DUMP["st"])}, prompt-end records {len(DUMP["pre"])}, prompt lens {DUMP["prompt_lens"]}, tokens {DUMP["n_tokens"]}', flush=True)
