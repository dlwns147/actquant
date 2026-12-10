"""E-0093 step 5 (d): pad-aware fixed copy of E-0090's hybrid quantized cache (hybrid90.Sess90 + statequant PACE schedule).

Left padding is kept. What changes (nothing in E-0090 / E-0068 / StateQuant files is edited; this module rebinds at runtime):
 1. KIVI K groups and the BF16 residual window per row in the row's OWN positions: row r with p_r left pads quantizes own
    positions [d0_r, target_r), target_r = ((n - p_r - KV_R) // KV_G) * KV_G, i.e. padded columns [p_r + d0_r, p_r + target_r).
    Pads never enter a group (no masking needed). Each row is quantized by itself (shape (1, h, L, d)), so the stored
    values are those of the same row run alone on the same raw values.
 2. PACE rounding counter per row from its first real token: statequant's _Carry starts a new sequence at position 0 for
    every row at the first padded column; here it starts at -p_r, so `hit = pos % period == 0 & pos > 0` falls on the row's own
    multiples of the prefill / decode periods (same rule as alone). Rounding hits are recorded (ROUNDS) for verification.
Use: sess = Sess93(model, kb, vb, pads); with own_positions(pads): model.generate(...)   (inside rt.context())."""
import contextlib, inspect, textwrap
import torch
from e61 import Sess61, KV_G, KV_R, fq_asym, fq_masked

OFFSET = None          # LongTensor (B,) = -pads, used when a new sequence starts
ROUNDS = []            # (layer, period, [own position per hit row], [row ids]) appended at every rounding hit (when RECORD)
RECORD = False


class Sess93(Sess61):
    """Sess90's per-layer K / V bits; groups and residual window per row in own positions."""

    def __init__(self, model, kb, vb, pads):
        super().__init__(model, dict(w=4, wq=None, kv=4, state='fp'))
        self.kb, self.vb = {int(i): int(b) for i, b in kb.items()}, {int(i): int(b) for i, b in vb.items()}
        assert sorted(self.kb) == sorted(self.vb) == self.att, (sorted(self.kb), self.att)
        self.pads = [int(x) for x in pads]; self.done = {i: [0] * len(self.pads) for i in self.att}

    @torch.no_grad()
    def quant_kv(self, cache, valid=None):      # valid is ignored: pads are outside every row's groups by construction
        for i in self.att:
            K, V = cache.layers[i].keys, cache.layers[i].values; n = K.shape[-2]; dn = self.done[i]
            for r, p in enumerate(self.pads):
                no = n - p; target = ((no - KV_R) // KV_G) * KV_G if no > KV_R else 0; d0 = dn[r]
                if target <= d0: continue
                a, b = p + d0, p + target
                K[r:r + 1, :, a:b] = fq_masked(K[r:r + 1, :, a:b], self.kb[i], KV_G, -2, None)
                V[r:r + 1, :, a:b] = fq_asym(V[r:r + 1, :, a:b], self.vb[i], KV_G, -1)
                dn[r] = target
                if i == self.att[0]: self.stats['kv_quant_tokens'] += target - d0
            self.kv_done[i] = min(dn) + min(self.pads)   # (informational only)


def _start_pos(B):
    if OFFSET is not None and OFFSET.numel() == B:
        return OFFSET.clone()
    return torch.zeros(B, dtype=torch.long)


_PATCHED = {}


def _install():
    """Rebind statequant.patch._Carry.__call__ to a copy whose new-sequence counter starts at OFFSET (= -pads) and which
    records rounding hits. The copy is made from the installed source with two exact one-line replacements (asserted)."""
    if _PATCHED: return
    import statequant.patch as SP
    src = textwrap.dedent(inspect.getsource(SP._Carry.__call__))
    a = "self.pos[layer] = torch.zeros(B, dtype=torch.long)"
    assert src.count(a) == 1, 'statequant _Carry.__call__ changed'
    src = src.replace(a, "self.pos[layer] = _E93._start_pos(B)")
    b = "Sk = fam.state_in(S, full)"
    assert src.count(b) == 1, 'statequant _Carry.__call__ changed (hit block)'
    src = src.replace(b, "_E93._rec(layer, period, pos, hit); " + b)
    ns = dict(SP.__dict__); import sys; ns['_E93'] = sys.modules[__name__]
    exec(compile(src, f'<e93 fixed copy of {SP.__file__}:_Carry.__call__>', 'exec'), ns)
    _PATCHED['call'] = SP._Carry.__call__
    SP._Carry.__call__ = ns['__call__']
    # decode steps that go through _step (step ops) keep their counter (continues from the prefill's per-row pos); record hits there too
    src2 = textwrap.dedent(inspect.getsource(SP._Carry._step))
    c = "Sq = fam.state_out(self.boundary(fam.state_in(S, full), layer, Piece(full, fam, layer, S0, pos)), S, full)"
    assert src2.count(c) == 1, 'statequant _Carry._step changed'
    src2 = src2.replace(c, "_E93._rec(layer, period, pos, hit); " + c)
    exec(compile(src2, f'<e93 fixed copy of {SP.__file__}:_Carry._step>', 'exec'), ns)
    _PATCHED['step'] = SP._Carry._step
    SP._Carry._step = ns['_step']


def _rec(layer, period, pos, hit):
    if RECORD:
        h = hit.cpu(); ROUNDS.append((int(layer), int(period), pos.cpu()[h].tolist(), torch.nonzero(h).view(-1).tolist()))


@contextlib.contextmanager
def own_positions(pads, record=False):
    """Inside: every new sequence (prefill) starts row r's PACE counter at -pads[r]."""
    global OFFSET, RECORD
    _install()
    OFFSET = -torch.as_tensor([int(x) for x in pads], dtype=torch.long); RECORD = record
    try:
        yield
    finally:
        OFFSET = None; RECORD = False
