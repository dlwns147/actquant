"""E-0022 (rloop iter 60, S7): band-uniform sampler over F_b = {arch in frame : b - delta <= memory(arch) <= b} (no torch needed).
Frame, byte formula, components and arch encoding are the unchanged E-0013 ones (e0013_frame.py: Frame / components / memory / to_arch).

Deficit orientation. For component j with option costs c_jk let M_j = max_k c_jk and the deficit d_jk = M_j - c_jk >= 0. With
Mmax = const + sum_j M_j the total deficit is D = Mmax - memory, so the band is D in [D_lo, D_hi] = [Mmax - b, Mmax - b + delta].
Integerize: r_jk = floor(d_jk / u). Then D/u - J < sum_j r_jk <= D/u (J = number of components = 324), so every band member has
sum r in [R_lo, R_hi] = [ceil(D_lo/u) - J, floor(D_hi/u)] (superset lower edge). G[j][s] = # completions of components j..J-1 whose
reduced sum lands in [R_lo, R_hi] given the prefix sum s (G[J][s] = 1 if R_lo <= s <= R_hi); all entries are sums of non-negative
counts (no cancellation). Sampling component by component with probability proportional to G[j+1][s + r_jk] is uniform on the superset
S_b; rejecting draws whose EXACT integer bytes fall outside [b - delta, b] (both ends) leaves a uniform draw on F_b."""
import math
import numpy as np


class BandFrame:
    def __init__(self, comps, const, budget, delta, unit=16384, exact_int=False):
        self.comps = comps; self.const = const; self.budget = int(budget); self.delta = int(delta); self.unit = unit
        self.lo_bytes = self.budget - self.delta
        J = len(comps); self.J = J
        maxs = [max(c[3]) for c in comps]; self.Mmax = const + sum(maxs)
        self.D_lo = self.Mmax - self.budget; self.D_hi = self.Mmax - self.lo_bytes
        assert self.D_lo >= 0, 'budget above the frame maximum'
        self.red = [[(m - x) // unit for x in c[3]] for c, m in zip(comps, maxs)]
        self.R_lo = max(0, -((-self.D_lo) // unit) - J); self.R_hi = self.D_hi // unit
        R = self.R_hi
        if exact_int:                                              # big-integer DP (known-answer check of the float64 DP)
            nxt = [1 if s >= self.R_lo else 0 for s in range(R + 1)]
            for j in range(J - 1, -1, -1):
                cur = [0] * (R + 1)
                for d in self.red[j]:
                    if d > R: continue
                    for s in range(R + 1 - d): cur[s] += nxt[s + d]
                nxt = cur
            self.G = None; self.N_int = nxt[0]; self.N = float(nxt[0]); return
        G = np.zeros((J + 1, R + 1)); G[J, self.R_lo:] = 1.0
        for j in range(J - 1, -1, -1):
            row = G[j]
            for d in self.red[j]:
                if d <= R: row[:R + 1 - d] += G[j + 1][d:]
        self.G = G; self.N = float(G[0][0])
        self.red_np = [np.array(r) for r in self.red]

    def draw_superset(self, rng):
        s = 0; out = []
        for j, ds in enumerate(self.red_np):
            t = s + ds; w = np.where(t <= self.R_hi, self.G[j + 1][np.minimum(t, self.R_hi)], 0.0)
            k = int(rng.choice(len(ds), p=w / w.sum())); out.append(k); s += int(ds[k])
        return out

    def true_bytes(self, idx):
        return self.const + sum(c[3][k] for c, k in zip(self.comps, idx))

    def in_band(self, m):
        return self.lo_bytes <= m <= self.budget

    def draw(self, rng, stats=None):
        while True:
            idx = self.draw_superset(rng); m = self.true_bytes(idx); ok = self.in_band(m)
            if stats is not None:
                stats['proposed'] = stats.get('proposed', 0) + 1; stats['accepted'] = stats.get('accepted', 0) + int(ok)
                if not ok: stats['rej_above' if m > self.budget else 'rej_below'] = stats.get('rej_above' if m > self.budget else 'rej_below', 0) + 1
            if ok: return idx


def frame_memory_moments(comps, const):
    """mean / sd / max of memory under the uniform distribution on the whole frame (independent components)."""
    mu = const + sum(np.mean(c[3]) for c in comps); var = sum(np.var(np.array(c[3], float)) for c in comps)
    return dict(mean_bytes=float(mu), sd_bytes=float(math.sqrt(var)), max_bytes=int(const + sum(max(c[3]) for c in comps)),
                min_bytes=int(const + sum(min(c[3]) for c in comps)))
