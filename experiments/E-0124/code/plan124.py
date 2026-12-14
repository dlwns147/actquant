"""E-0124 p1: copy of E-0121 plan121.py; joint() sweeps the exchange rate (lam x alpha) at caps x L. usage: python plan124.py joint <kvcal> <calib118> <fit121b.json> <reservation.json> <out_dir> <caps> <L list>"""
"""E-0121 p1 (2)-(3): KV width maps and the joint KV x state plans.
(2) Kmix: exact multiple-choice knapsack over the 64 KV units (menu {2, 3, 4}, cost = kvcal121 c(u, w)) at sum_u w_u <= 64 x avg (avg 2.5 / 3.0 / 3.5;
    KV bytes per token = sum_u (32 w_u + 8), linear in sum w, so the width sum IS the byte budget). DP over the width sum (64 x 4 + 1 cells).
(3) Joint: one multiple-choice knapsack over KV units {2, 3, 4} and state heads {2, 4, 6, 8, 16, 32} under the per-sequence cap M at a target length L:
      KV(L) = RING + up128(L) x sum_u (32 w_u + 8)  (L = KV tokens held, prompt + output: the prompt's "bytes per token x L");
      state = sum_h head_bytes(w_h) + PW queue + counters (plan118) + codec scratch + conv  (option 'fp32 state' = FP32 + conv, cost 0);
      overheads = QRING 2 MiB + STAGE 1 MiB (persistent ledger items; the SnapKV-D scorer transient is NOT charged: a plan that holds L tokens
      never compacts before L in this accounting; the runner's B_b still charges it at a compaction, so such a cell may compact a little before L);
      total <= M. If even the cheapest plan cannot hold L at M, L is lowered in steps of 128 to the largest feasible value (recorded L_used).  Cost on one scale = teacher-forced JSD (nats / token) of the trace runs (run121 --trace, the deployed vLLM cache path):
      KV part  = beta  x sum_u c_kv(u, w_u)   (c_kv = kvcal121 HF per-unit JSD; beta fitted on whole KV plans K2 / K3 / K4 / Kmix measured by run121),
      state    = alpha x sum_h c_s(h, w_h)    (c_s = calib118 Eq. 8 cost; alpha fitted on whole state plans S-9 / S15 / S20 / S30 / ALL16 measured by run121),
      both fits least squares through the origin (fit121.json). Exact solution: the KV part depends only on S = sum_u w_u (129 values) -> for every S
      the KV-only DP gives the best width map, the state-only DP (128 B cells, one pass, all budgets) gives the best state plan for the remaining bytes;
      the joint optimum is the best S.
usage: python plan121.py kv <kvcal121.pt> <out_dir>                      -> kv_mix25.json, kv_mix30.json, kv_mix35.json
       python plan121.py joint <kvcal121.pt> <calib118.pt> <fit121.json> <reservation.json> <out_dir> <caps MB> <L list> [P_ref]"""
import json, sys
import numpy as np
import torch
NL, NKV, U = 8, 4, 64
KW = [2, 3, 4]


def kv_dp(cost):
    """cost [64, 3] -> best[S] (min cost with sum w == S, S = 128..256) and the maps."""
    INF = float('inf'); best = {0: (0.0, [])}
    for u in range(U):
        nb = {}
        for s, (c, ws) in best.items():
            for j, w in enumerate(KW):
                t = s + w; v = c + float(cost[u, j])
                if t not in nb or v < nb[t][0]: nb[t] = (v, ws + [w])
        best = nb
    return best


def wmap(ws): return [[[ws[(l * 4 + h) * 2 + k] for k in range(2)] for h in range(NKV)] for l in range(NL)]


def kv_plans(kvcal, out):
    C = torch.load(kvcal, weights_only=False); cost = C['cost'].numpy(); best = kv_dp(cost)
    res = {}
    for avg in (2.5, 3.0, 3.5):
        S = int(round(64 * avg)); s_opt = min((s for s in best if s <= S), key=lambda s: best[s][0])
        c, ws = best[s_opt]; W = wmap(ws)
        hist = {w: ws.count(w) for w in KW}
        per_layer = [dict(K=[W[l][h][0] for h in range(NKV)], V=[W[l][h][1] for h in range(NKV)]) for l in range(NL)]
        name = f'kv_mix{int(avg * 10)}'
        json.dump(dict(W=W, avg=sum(ws) / 64, sum_w=sum(ws), target_avg=avg, cost=c, hist=hist, ptok=sum(32 * w + 8 for w in ws), per_layer=per_layer,
                       K_mean=float(np.mean([w for i, w in enumerate(ws) if i % 2 == 0])), V_mean=float(np.mean([w for i, w in enumerate(ws) if i % 2 == 1]))),
                  open(f'{out}/{name}.json', 'w'), indent=1)
        res[name] = dict(avg=sum(ws) / 64, cost=c, hist=hist, K_mean=float(np.mean(ws[0::2])), V_mean=float(np.mean(ws[1::2])))
        print(name, json.dumps(res[name]))
    return res


D = 128; QUEUE_PER_HEAD = 8 * (D + D + 8)
SW = [2, 4, 6, 8, 16, 32]
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)


def state_dp(cost, cap_cells):
    """plan118's DP (all budgets in one pass): dpv[c] = min cost with head bytes <= 128 c; back pointers for reconstruction."""
    n = cost.shape[0]; units = [head_bytes(b) // 128 for b in SW]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    dpv = torch.full((cap_cells + 1,), float('inf'), dtype=torch.float64, device=dev); dpv[0] = 0
    back = torch.full((n, cap_cells + 1), -1, dtype=torch.int8, device=dev)
    cst = torch.tensor(cost, dtype=torch.float64, device=dev)
    for i in range(n):
        nxt = torch.full_like(dpv, float('inf'))
        for j, u in enumerate(units):
            if u > cap_cells: continue
            trial = dpv[:cap_cells + 1 - u] + cst[i, j]; better = trial < nxt[u:]
            nxt[u:] = torch.where(better, trial, nxt[u:]); back[i, u:] = torch.where(better, torch.full_like(back[i, u:], j), back[i, u:])
        dpv = nxt
    run = torch.cummin(dpv, 0)                                                       # 'bytes <= c': best over smaller budgets
    return dpv.cpu(), run.values.cpu(), run.indices.cpu(), back.cpu(), units


def state_plan(back, units, c_end):
    n = back.shape[0]; out = np.empty(n, dtype=np.int64); rem = int(c_end)
    for i in range(n - 1, -1, -1):
        j = int(back[i, rem]); assert j >= 0, (i, rem); out[i] = j; rem -= units[j]
    assert rem == 0
    return out


def joint(kvcal, calib, fitf, resf, out, caps, Ls, lams=(1 / 16, 1 / 4, 1, 4, 16), Pref=400):
    """E-0124: same exact knapsack as plan121.joint, with the exchange rate swept: state cost = lam x alpha x sum c_s (KV part beta x sum c_kv unchanged)."""
    import bytes116 as BY
    C = torch.load(kvcal, weights_only=False); kc = C['cost'].numpy(); best = kv_dp(kc)
    Cs = torch.load(calib, weights_only=False); sc = Cs['cost'].numpy().astype(np.float64); names, Hs = Cs['names'], Cs['H']; assert Cs['widths'] == SW
    F = json.load(open(fitf)); alpha0, beta = F['alpha'], F['beta']
    L_ = BY.Ledger(json.load(open(resf))['model'])
    FP32, CONV, SCR = 50331648, 1179648, 2162688
    queue = sc.shape[0] * QUEUE_PER_HEAD + 4 * len(names)
    cap_cells = (head_bytes(32) * sc.shape[0]) // 128
    dpv, run, arg, back, units = state_dp(sc, cap_cells)
    res = {}; seen = {}
    for M in caps:
        for L in Ls:
            for lam in lams:
              alpha = alpha0 * lam; lt = {1 / 16: '1o16', 1 / 4: '1o4', 1: '1', 4: '4', 16: '16'}[lam]
              Lu = L
              while True:
                n = Lu; ov = BY.QRING + BY.STAGE; cands = []
                for S, (kcst, ws) in best.items():
                    kvb = L_.RING + BY.up(n) * sum(32 * w + 8 for w in ws)
                    rest = int(M * 1e6) - kvb - ov
                    if rest >= FP32 + CONV: cands.append((beta * kcst, S, 'fp32', None, kvb, FP32 + CONV))
                    hb = rest - queue - SCR - CONV
                    if hb >= 0:
                        c = min(hb // 128, cap_cells); c_end = int(arg[c]); v = float(run[c])
                        if np.isfinite(v): cands.append((beta * kcst + alpha * v, S, 'plan', c_end, kvb, c_end * 128 + queue + SCR + CONV))
                if cands or Lu <= 128: break
                Lu -= 128
              key = f'M{M}_L{L // 1024}K_lam{lt}'
              if not cands: res[key] = dict(feasible=False); print(key, 'infeasible'); continue
              tot, S, kind, c_end, kvb, stb = min(cands, key=lambda x: x[0])
              ws = best[S][1]; W = wmap(ws)
              r = dict(M=M, L=L, lam=lam, L_used=Lu, n_live=Lu, cost=tot, kv_cost=beta * best[S][0], state_cost=tot - beta * best[S][0], kv_sum_w=S, kv_avg=S / 64, kv_bytes=kvb,
                       kv_ptok=sum(32 * w + 8 for w in ws), state_kind=kind, state_bytes=stb, overhead=ov, total=kvb + stb + ov, slack=int(M * 1e6) - (kvb + stb + ov), W=W,
                       kv_hist={w: ws.count(w) for w in KW}, K_mean=float(np.mean(ws[0::2])), V_mean=float(np.mean(ws[1::2])))
              sig = None
              if kind == 'plan':
                  j = state_plan(back, units, c_end); bits = torch.tensor([SW[i] for i in j]); plan = {}; off = 0
                  for nm, H in zip(names, Hs): plan[nm] = (bits[off:off + H].clone(), Cs['w'][nm]); off += H
                  pb = sum(head_bytes(int(b)) for b in bits) + queue
                  fn = f'plan_J{M}L{L // 1024}x{lt}.pt'
                  torch.save({'class': 'GGA', 'bits': 4, 'group': Cs['group'], 'pivots': int((bits == 16).sum()), 'candidates': SW, 'plan': plan}, f'{out}/{fn}')
                  r.update(state_plan=fn, state_plan_bytes=pb, state_hist={b: int((bits == b).sum()) for b in SW})
                  sig = (tuple(ws), tuple(int(b) for b in bits))
              else: sig = (tuple(ws), 'fp32')
              r['sig_dup_of'] = seen.get((M, sig)); seen.setdefault((M, sig), key)
              fk = f'kv_J{M}L{L // 1024}x{lt}.json'
              json.dump(dict(W=W, avg=S / 64, note=f'joint KV map M {M} L {L} lam {lam}'), open(f'{out}/{fk}', 'w')); r['kv_plan'] = fk
              res[key] = r
              print(key, json.dumps({k: v for k, v in r.items() if k not in ('W', 'frontier')}))
    json.dump(dict(alpha=alpha0, beta=beta, P_ref=Pref, plans=res), open(f'{out}/joint124.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'kv': kv_plans(sys.argv[2], sys.argv[3])
    else:
        joint(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], [int(x) for x in sys.argv[7].split(',')], [int(x) for x in sys.argv[8].split(',')])
