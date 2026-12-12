"""E-0100 revision 3: the four whole-run arms on ONE packed engine (E-0098 exec_7 arena path, packed98.EngineArena).
R  = W4 + KV4 (packed arena) + fp32 recurrent state (state_store None)
K  = W4 + KV3 + fp32 state
S  = W4 + KV4 + GGA@44 packed state (packed98 S3_GGA44 codec, held packed between steps)
Sb = W4 + KV4 + bf16 packed state (new: Bf16Store below; the state is held bf16 between steps, decoded to fp32 for the layer's forward and re-rounded after it)
Import this module BEFORE using packed98.main / build: it patches gen98.resolve and packed98.build so that --row R|K|S|Sb works."""
import torch
import gen98 as G98
import packed98 as P

ARMS = {'R': ('U4', None, None), 'K': ('U3', None, None), 'S': ('U4', None, 'S3_GGA44'), 'Sb': ('U4', None, 'BF16'),
        'K2': ('U2', None, None), 'S5': ('U4', None, 'S2_GGA_PW'),
        'K3S5': ('U3', None, 'S2_GGA_PW'), 'K3Sb': ('U3', None, 'BF16'), 'K2S5': ('U2', None, 'S2_GGA_PW'), 'K2Sb': ('U2', None, 'BF16')}   # PI 12-12 18:xx: low-bit KV x state (user)   # PI 12-12 06:0x: dose arms (descriptive)


class Bf16Store(P.StateStore):
    """state of every GDN layer held as bf16 between steps. kind 'BF16'. check=True counts values where decode != the independent fake value x.to(bf16).float()."""
    def __init__(s, model, check=False):
        s.model, s.kind, s.method, s.bits, s.check = model, 'BF16', None, None, check
        s.cur = None; s.pre = None; s.last = None; s.li_of = {}; s.mism = {'state': 0, 'queue': 0, 'values': 0}; s.slices = []; s.pw = None
        s.gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]; s.handles = []
        for j, m in enumerate(s.gdn):
            s.handles.append(m.register_forward_pre_hook(lambda mod, a, j=j: s._before(j)))
            s.handles.append(m.register_forward_hook(lambda mod, a, o, j=j: s._after(j)))

    def encode(s, x): return dict(x=x.to(torch.bfloat16))
    def decode(s, d): return d['x'].float()

    def begin_prefill(s): s.cur = None; s.pre = {}
    def end_prefill(s): pass
    def begin_step(s, sl): s.cur = sl

    def _before(s, j):
        sl = s.cur
        if sl is None: return
        rs = sl.cache.layers[s.eng_rec[j]].recurrent_states; rs[next(iter(rs))] = s.decode(sl.state['S'][j])

    def _after(s, j):
        sl = s.cur
        if sl is None: return                              # batch-1 prefill: state stays fp32 until join()
        rs = sl.cache.layers[s.eng_rec[j]].recurrent_states; key = next(iter(rs)); x = rs[key]
        d = s.encode(x); s._cmp(s.decode(d), x.to(torch.bfloat16).float(), 'state')
        sl.state['S'][j] = d; rs[key] = None

    def join(s, sl, r, c1):
        st = sl.state
        for j, i in enumerate(s.eng_rec):
            rs = c1.layers[i].recurrent_states; key = next(iter(rs)); x = rs[key]; d = s.encode(x)
            s._cmp(s.decode(d), x.to(torch.bfloat16).float(), 'state')
            if j not in st['S']: st['S'][j] = {n: t.new_zeros((P.MF,) + t.shape[1:]) for n, t in d.items()}
            for n, t in d.items(): st['S'][j][n][r] = t[0]
            rs[key] = None


_orig_build = P.build


def build(model, tok, att, label, kv_pick, state, capture=False, check=False, pack_state=True):
    if state != 'BF16': return _orig_build(model, tok, att, label, kv_pick, state, capture=capture, check=check)
    specs_of = lambda L: G98.kv_specs(label, kv_pick, att, L)
    st = Bf16Store(model, check=check); eng = P.EngineArena(model, specs_of, state_store=st, capture=capture); st.eng_rec = eng.rec
    import contextlib
    return eng, contextlib.nullcontext


def resolve(row, rows_json=None):
    label, pk, state = ARMS[row]
    return label, pk, state, dict(bytes_gib=None, pick=dict(arm=row, kv=label, state=state))


G98.resolve = resolve
P.build = build
