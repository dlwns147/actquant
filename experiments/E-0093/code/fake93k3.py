"""E-0093 step 12: the fake path of engine93sp3 = fake93k (rule (a), rot_kept=True) + the deferred-mask rule (engine93sp3.DeferMask,
the same code as the packed engine): masks at the first K-group quantization (prefill for n >= R; for n < R at the decode step
that feeds the row's 128th token, from a batch-1 forward over those 128 ids). fake93k.py stays untouched (lane E-0093-s11lane2)."""
import engine93sp3 as SP3, fake93k as FK2


class Engine(SP3.DeferMask, FK2.Engine):
    def __init__(s, model, rot_kept=True):
        super().__init__(model, rot_kept); s._init_defer()

    def alloc(s, B, Tmax):
        super().alloc(B, Tmax); s.dec = {}; s.hist = {}
