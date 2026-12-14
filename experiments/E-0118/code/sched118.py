"""E-0118 p1: PK schedule + SnapKV-D cap-hit fallback sized to a per-sequence cap M (bytes), on the E-0116 bytes116 ledger.
Arms: PK  = fp32 GDN state (50,331,648) + conv (1,179,648);
      SPK = GGA@4+PW codes (E-0111 mem111 'codes' 9,088,000) + codec decode scratch (mem111 'dec_scratch' 2,162,688; the codec's conversion
            workspace, counted as the prereg accounting asks) + conv. State saving vs PK = 39,080,960 B.
Persistent extra for both arms (the fallback machinery is installed from token 0): SnapKV obs-query ring QRING = 2 MiB.
KV schedule (one for all 8 attention layers; PK's per-layer arenas are uniform with F = 2 at these budgets, as pm111 at 144.83 MB):
  KV budget B = M - fixed - QRING - STAGE (STAGE = one g128 group fp32 staging, 1 MiB, live at a stage crossing / re-coding);
  T_b (b = 16, 8, 4) = the largest multiple of 128 with kv(b, L) <= B (0 when even L = 128 does not fit), stage(L) = #{T_k < L} -> [16, 8, 4, 2].
Fallback: once at width 2 and the ledger would exceed M, every 128 decode steps the generated KV outside the 128-token recent window is cut to
  B_b - 128 tokens by SnapKV-D (vllm113), prompt + window protected. B_b = largest value with the ledger at the compaction step
  (bytes116.Ledger.evict(2, P, B_b) with this arm's fixed bytes) <= M. If B_b < 128 (M below the arm's floor: prompt + window do not fit at 2 b)
  the arm runs at the floor B_b = 128 (prompt + window only) and every such row is flagged feasible = False with its ledger peak > M.
The ledger peak of a whole trajectory (L = P .. P + 16,384) is simulate()['peak']; the runner refuses to start an item whose peak > M."""
import json, sys
import bytes116 as BY

FP32, CONV, COD, SCR = 50331648, 1179648, 9088000, 2162688
S20, S30 = 19999840, 29998688                     # p2: plan118 bytes of plan_S20 / plan_S30 (heads, fp32 = 4 d_k d_v, + PW queue + counters; plans118.json 'bytes')
ALL16 = 768 * 2 * 128 * 128 + 1622112          # p3: plan_ALL16 (every head fp16 = 2 d_k d_v) + the same PW queue + counters = 26,787,936 B (bytes_formula, pw_m 8)
P5 = dict(S15=14999904, S25=24997984, S40=39998560, S50=49987680)   # p5: plan118 bytes (plans118_p5.json 'bytes')
FIXED = dict(PK=FP32 + CONV, SPK=COD + SCR + CONV, S20=S20 + SCR + CONV, S30=S30 + SCR + CONV, ALL16=ALL16 + SCR + CONV, **{k: v + SCR + CONV for k, v in P5.items()})   # S20 / S30: same codec scratch as SPK (fp32 heads update their shadow in place)
QRING, STAGE, WIN, BUF, CAP = BY.QRING, BY.STAGE, 128, 128, 16384


class Sched:
    def __init__(s, model, arm, M):
        s.L = BY.Ledger(model); s.arm, s.M = arm, int(M); s.fixed = FIXED[arm]
        s.B = s.M - s.fixed - QRING - STAGE
        s.T = []
        for b in (16, 8, 4):
            t = 0
            while s.L.kv(b, t + 128) <= s.B: t += 128
            s.T.append(t)
        for i in (1, 2): s.T[i] = max(s.T[i], s.T[i - 1])           # monotone thresholds (a width that never fits is skipped)

    def width(s, L): return [16, 8, 4, 2][sum(1 for t in s.T if t < L)]

    def evict_total(s, P, Bb):
        e = s.L.evict(2, P, Bb, 'snap'); return e['total'] - s.L.fixed + s.fixed      # evict() counts fp32 + conv (ledger default): swap in this arm's state bytes

    def Bb(s, P):
        lo, hi = 0, 1 << 16
        while lo < hi:
            m = (lo + hi + 1) // 2
            if s.evict_total(P, m) <= s.M: lo = m
            else: hi = m - 1
        return lo

    def kvL(s, L):
        b = s.width(L); return s.L.kv(b, L)

    def simulate(s, P, n_gen=CAP):
        """ledger over the trajectory: lengths seen by attention (compact c) for L = P .. P + n_gen; eviction when c - P == B_b + 128."""
        Bb = s.Bb(P); peak = (0, None); c = P; first = None; rounds = 0
        crosses = set(t + 1 for t in s.T)
        feas = Bb >= 128
        if not feas: Bb = 128                                            # floor: prompt + the 128-token window only (keep 0); ledger > M, flagged
        for step in range(n_gen):
            v = s.kvL(c) + s.fixed + QRING + (STAGE if c in crosses else 0)
            if v > peak[0]: peak = (v, ('kv', c))
            if c - P >= Bb + WIN:                                        # compaction step (before this step's token is placed)
                ev = s.evict_total(P, Bb)
                if ev > peak[0]: peak = (ev, ('evict', c))
                assert s.width(c) == 2, (s.arm, s.M, c, s.T)
                c = P + Bb; rounds += 1; first = step if first is None else first
            c += 1
        return dict(P=P, Bb=Bb, feasible=feas, peak=peak[0], peak_at=peak[1], ok=peak[0] <= s.M, first_evict_step=first, rounds=rounds)

    def info(s):
        return dict(arm=s.arm, M=s.M, fixed=s.fixed, kv_budget=s.B, T=s.T, bits=[8, 4, 2],
                    tokens_at_2b=max(n for n in range(0, 40000, 128) if s.L.kv(2, n) <= s.B))


if __name__ == '__main__':
    model = json.load(open(sys.argv[1]))['model']; Ms = [int(float(x) * 1e6) for x in sys.argv[2].split(',')]
    for M in Ms:
        for arm in ('PK', 'SPK', 'S15', 'S20', 'S25', 'S30', 'S40', 'S50', 'ALL16'):
            S = Sched(model, arm, M); r = [S.simulate(P) for P in (64, 128, 256, 512, 1024)]
            print(json.dumps(S.info()), json.dumps([{k: x[k] for k in ('P', 'Bb', 'feasible', 'ok', 'peak', 'first_evict_step') if k in x} for x in r]))
