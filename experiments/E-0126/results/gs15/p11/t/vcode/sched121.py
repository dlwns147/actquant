"""E-0121 p1: KV schedules at a per-sequence cap M (bytes) on the E-0116 bytes116 ledger = sched118 generalized to the KV menu {4, 3, 2} (D-097).
KV modes:
  PK    : 16 -> 8 -> 4 -> 2 by position (sched118 verbatim: T_b = largest multiple of 128 with kv(b, L) <= B, b = 16, 8, 4).
  PK432 : 4 -> 3 -> 2 by position, 4-bit from token 0 (prompt coded at 4 b at prompt end); T_4, T_3 by the same rule (b = 4, 3).
  static: per-unit width map W[l][h][kv] in {2, 3, 4} (8 attention layers x 4 KV heads x K / V = 64 units), from token 0 (K4 / K3 / K2 = every unit b).
KV bytes of a static plan (KIVI g128 + the bf16 ring, as bytes116 Ledger.kv): per token sum_u (32 w_u + 8) = codes 256 w_u / 8 + fp16 scale + min
  (K: per channel over 128 tokens = 256 x 4 B / 128; V: per token per 128-channel group = 2 x 4 B) -> uniform b gives 2,048 b + 512 = reservation
  per_tok[b] exactly (asserted); kv(n) = RING + per_tok * up128(n).
State fixed bytes (FIXED): sched118's table (PK = fp32 state + conv; SPK = GGA@4+PW codes + codec scratch + conv; S20 / S30 / ALL16 / P5 plans
  + scratch + conv) and any other plan by bytes (Sched(..., fixed=<bytes>)).
KV budget B = M - fixed - QRING (2 MiB) - STAGE (1 MiB). Fallback (SnapKV-D, vllm113): once at the lowest width (PK*: 2; static: the plan itself)
  and the ledger would exceed M, the generated KV outside the 128 window is cut to B_b - 128; B_b = largest with the compaction-step ledger
  (bytes116 Ledger.evict at width 2 with its KV bytes replaced by this plan's) <= M; B_b < 128 -> floor 128, feasible = False (as sched118)."""
import json, sys
import bytes116 as BY
import sched118 as S118

FIXED = dict(S118.FIXED)
QRING, STAGE, WIN, BUF, CAP = BY.QRING, BY.STAGE, 128, 128, 16384
NL, NKV = 8, 4


def unit_tok(b): return 32 * b + 8


def plan_tok(W):
    """per-token KV bytes of a width map W [8][4][2]."""
    return sum(unit_tok(int(W[l][h][k])) for l in range(NL) for h in range(NKV) for k in range(2))


def uniform(b): return [[[b, b] for _ in range(NKV)] for _ in range(NL)]


class Sched:
    def __init__(s, model, kv, state, M, W=None, fixed=None):
        s.L = BY.Ledger(model); s.kv_mode, s.arm, s.M = kv, state, int(M)
        s.fixed = int(fixed) if fixed is not None else FIXED[state]
        s.B = s.M - s.fixed - QRING - STAGE
        if kv in ('K4', 'K3', 'K2'): W = uniform(int(kv[1]))
        s.W = W
        if W is not None:
            s.ptok = plan_tok(W)
            for b in (2, 3, 4): assert plan_tok(uniform(b)) == s.L.PT[b]
            s.ladder, s.T = None, []
        else:
            s.ladder = {'PK': (16, 8, 4, 2), 'PK432': (4, 3, 2)}[kv]
            s.T = []
            for b in s.ladder[:-1]:
                t = 0
                while s.kvb(b, t + 128) <= s.B: t += 128
                s.T.append(t)
            for i in range(1, len(s.T)): s.T[i] = max(s.T[i], s.T[i - 1])
            s.T_rule = list(s.T)
            if kv == 'PK432':
                # the compaction ledger at 2 b (codes + scorer transient ~6.7 KB / token) binds BEFORE 3-b storage (6,656 B / token) runs out, so
                # the rule's T_3 can lie beyond the first compaction; eviction must happen at the lowest width (vllm113 re-codes at 2 b):
                # T_3 := min(T_3, min_P (P + B_b(P) + 127) floored to 128) and T_4 := min(T_4, T_3)  (one threshold set for all rows, P < 2048)
                lim = min(P + s.Bb(P) + WIN - 1 for P in range(0, 2048)) // 128 * 128
                s.T[1] = min(s.T[1], lim); s.T[0] = min(s.T[0], s.T[1])

    def kvb(s, b, n):
        return s.L.kv(b, n)

    def width(s, L):
        if s.ladder is None: return 'W'
        return s.ladder[sum(1 for t in s.T if t < L)]

    def kvL(s, L):
        if s.ladder is None: return s.L.RING + s.ptok * BY.up(L)
        return s.kvb(s.width(L), L)

    def lowest(s): return 'W' if s.ladder is None else s.ladder[-1]

    def evict_total(s, P, Bb):
        e = s.L.evict(2, P, Bb, 'snap'); n = e['n_live']
        kv = s.kvL(n) if s.ladder is None else s.L.kv(2, n)
        return e['total'] - s.L.kv(2, n) + kv - s.L.fixed + s.fixed

    def Bb(s, P):
        lo, hi = 0, 1 << 16
        while lo < hi:
            m = (lo + hi + 1) // 2
            if s.evict_total(P, m) <= s.M: lo = m
            else: hi = m - 1
        return lo

    def simulate(s, P, n_gen=CAP):
        Bb = s.Bb(P); peak = (0, None); c = P; first = None; rounds = 0
        crosses = set(t + 1 for t in s.T)
        feas = Bb >= 128
        if not feas: Bb = 128
        for step in range(n_gen):
            v = s.kvL(c) + s.fixed + QRING + (STAGE if c in crosses else 0)
            if v > peak[0]: peak = (v, ('kv', c))
            if c - P >= Bb + WIN:
                ev = s.evict_total(P, Bb)
                if ev > peak[0]: peak = (ev, ('evict', c))
                assert s.width(c) == s.lowest(), (s.kv_mode, s.arm, s.M, c, s.T)
                c = P + Bb; rounds += 1; first = step if first is None else first
            c += 1
        return dict(P=P, Bb=Bb, feasible=feas, peak=peak[0], peak_at=peak[1], ok=peak[0] <= s.M, first_evict_step=first, rounds=rounds)

    def fits(s, P, n_gen=CAP):
        """no compaction within n_gen generated tokens for prompt length P (B_b + 128 >= n_gen): the Kmix 'fits' rule (decided with the
        largest pilot prompt, so it holds for every pilot item)."""
        return s.Bb(P) + WIN >= n_gen

    def info(s):
        return dict(kv=s.kv_mode, arm=s.arm, M=s.M, fixed=s.fixed, kv_budget=s.B, T=s.T, ladder=s.ladder, ptok=getattr(s, 'ptok', None),
                    avg_width=(sum(int(x) for l in s.W for h in l for x in h) / 64) if s.W is not None else None)


if __name__ == '__main__':
    model = json.load(open(sys.argv[1]))['model']; Ms = [int(float(x) * 1e6) for x in sys.argv[2].split(',')]
    for M in Ms:
        for kv in ('PK', 'PK432', 'K4', 'K3', 'K2'):
            for st in ('PK', 'SPK', 'S20', 'S30'):
                S = Sched(model, kv, st, M); r = [S.simulate(P) for P in (64, 256, 1024)]
                print(json.dumps(S.info()), json.dumps([{k: x[k] for k in ('P', 'Bb', 'feasible', 'ok', 'peak', 'first_evict_step')} for x in r]))
