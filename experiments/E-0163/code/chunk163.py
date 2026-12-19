"""E-0163 p2 step 2: the real 128-token chunk path against the frozen reference.
usage: chunk163.py cap_chunk.pt plan.pt out_prefix layers(all|a,b) 
Per item and GDN layer: vLLM's FLA prompt kernel (captured q,k,v,g,beta of every 128-token piece, exactly the piece calls of the real chunked prefill) runs from the carried state; at the end of EVERY piece the fp32 state is
encoded by the packed engine (G9.init_state, FD=1: the engine's prompt-end encode, queue empty) and the carry for the next piece is the packed DECODED state (the state the engine really holds).
Against the frozen reference (ref163.RF.fit_parts of the same fp32 state): codes / row units / col factors / decoded O unequal, classified as in st163 (explained / unexplained).
The carried prompt-end state of the packed path is saved in cap format (out_prefix_S0.pt) so that st163 can run the transition to single-token decoding with the queue (fill 0 -> 8, rollover) on it."""
import os, sys, time, torch
import ref163 as RF
import fq161 as fq125, gdn126s as G, gdn126 as G0, gdn159 as G9
import st163 as ST
import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as QG
dev = 'cuda'; fla = QG.fla_chunk_gated_delta_rule
cap, planf, outp, lays = sys.argv[1:5]
C = torch.load(cap, map_location='cpu'); R = len(C['layers']); fq125.load_plan(planf)
CA = torch.load('/SSD/actquant_rloop/E-0159/cap/cap_a.pt', map_location='cpu')          # A_log / dt_bias are model weights (same for every item)
LAY = list(range(24)) if lays == 'all' else [int(x) for x in lays.split(',')]
tot = {}; unexpl = []; S0out = [dict() for _ in range(R)]; t0 = time.time(); stat = {}
for j in LAY:
    bits, wt = fq125.S['plan'][j]; L = G0.Lay(bits, wt, dev); bw = torch.tensor(L.bits, device=dev, dtype=torch.int32); qm = bw < 16; m4_ = qm[None, :, None, None]
    for r in range(R):
        lay = C['layers'][r][j]; S = None
        for pi, p in enumerate(lay['pieces']):
            q, k, v, g, b = [p[n].to(dev) for n in ('q', 'k', 'v', 'g', 'beta')]; H, V, K = v.shape[2], v.shape[3], k.shape[3]
            if S is None: S = torch.zeros(1, H, V, K, device=dev)
            cu = p['cu'].to(dev) if p['cu'] is not None else None
            o, S = fla(q=q, k=k, v=v, g=g, beta=b, initial_state=S.contiguous(), output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=p['l2'])
            S = S.float().contiguous()                                  # [1,H,V,K], the fp32 state at the piece end
            d = G9.new_state(L, 1, dev); G9.init_state(S, L, d, FD=1)    # packed encode (prompt-end encode = the chunk-end encode)
            St = S.transpose(-1, -2).contiguous(); dec0, rf0, cc0, zz0 = RF.fit_parts(St, bw, L.w)
            Zp, RRp, CCp = G9.dense_parts(L, d); Op = G9.dense_O(L, d)
            cnt = dict(code=((zz0 != Zp) & m4_).sum((2, 3)).cpu(), row=(((rf0 != RRp) & m4_).float().amax(-1)).sum(2).cpu(), col=((cc0 != CCp) & qm[None, :, None]).sum(2).cpu(), O=((dec0 != Op) & m4_).sum((2, 3)).cpu(),
                       Opiv=((St.half().float() != Op) & (bw == 16)[None, :, None, None]).sum((2, 3)).cpu())
            rel = ((dec0 - Op).abs() / (dec0.abs() * 2.0 ** -23).clamp_min(1e-30)); rel = torch.where(m4_ & (dec0 != Op), rel, torch.zeros_like(rel)); cnt['Omaxulp'] = rel.amax((2, 3)).cpu()
            sel = ((cnt['code'] > 0) | (cnt['row'] > 0) | (cnt['col'] > 0)).nonzero(); cu_ = None
            if len(sel):
                ri, hi = sel[:, 0].to(dev), sel[:, 1].to(dev)
                cu_ = ST.classify(St[ri, hi], St[ri, hi], L.w[hi], bw[hi], (RRp[ri, hi], CCp[ri, hi], Zp[ri, hi]), (rf0[ri, hi], cc0[ri, hi], zz0[ri, hi]), 'same')
                for kk in ('code_unexpl', 'row_unexpl', 'col_unexpl'):
                    for i in (cu_[kk] > 0).nonzero()[:, 0].tolist(): unexpl.append((j, r, pi, int(hi[i]), bits[int(hi[i])] if hasattr(bits, '__getitem__') else -1, kk, int(cu_[kk][i])))
            last = pi == len(lay['pieces']) - 1
            for h, bb in enumerate(L.bits):
                s = stat.setdefault(int(bb), dict(head_boundaries=0, codes_unequal=0, row_unequal=0, col_unequal=0, O_unequal=0, O_unequal_in_heads_with_equal_parts=0, O_max_ulp=0.0, Opiv_unequal=0, code_unexpl=0, row_unexpl=0, col_unexpl=0, boundaries_prompt_end=0, interior=0))
                s['head_boundaries'] += 1; s['codes_unequal'] += int(cnt['code'][0, h]); s['row_unequal'] += int(cnt['row'][0, h]); s['col_unequal'] += int(cnt['col'][0, h]); s['O_unequal'] += int(cnt['O'][0, h]); s['Opiv_unequal'] += int(cnt['Opiv'][0, h]); s['O_max_ulp'] = max(s['O_max_ulp'], float(cnt['Omaxulp'][0, h])); s['O_unequal_in_heads_with_equal_parts'] += int(cnt['O'][0, h]) if int(cnt['code'][0, h]) + int(cnt['row'][0, h]) + int(cnt['col'][0, h]) == 0 else 0
                s['boundaries_prompt_end' if last else 'interior'] += 1
            if cu_ is not None:
                for i in range(len(sel)):
                    s = stat[int(L.bits[int(sel[i, 1])])]
                    for kk in ('code_unexpl', 'row_unexpl', 'col_unexpl'): s[kk] += int(cu_[kk][i])
            S = Op.transpose(-1, -2).contiguous()                            # packed decoded state = the carried state for the next piece
        S0out[r][j] = dict(A_log=CA['layers'][0][j]['A_log'], dt_bias=CA['layers'][0][j]['dt_bias'], S0=S[0].cpu(), a=lay['a'], b=lay['b'], q=lay['q'], k=lay['k'], v=lay['v'])
    print('layer', j, 'done', round(time.time() - t0), 's', flush=True)
torch.save(dict(items=[x[0] for x in C['items']], layers=S0out), f'{outp}_S0.pt')
import json; json.dump(dict(plan=planf, stat=stat, unexplained=unexpl, pieces=[[len(x[j]['pieces']) for j in LAY[:1]] for x in C['layers']], prompts=C['items']), open(f'{outp}.json', 'w'), indent=1)
for bb in sorted(stat): print('width', bb, stat[bb])
print('unexplained entries', len(unexpl), unexpl[:10])
