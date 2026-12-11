"""E-0098 exec_11: engine98f + fast packed state stores (code/state98f.py). Import before hyb93b (engine98f sets MF).
Differences from engine98f.EngineF: rows with a FastStore (S2, S3, Sb) run under the CUDA graph and may be compacted (their queue
entries are per row); everything else (attention, W4 GEMM, sampler, compaction rules) is engine98f's.
build(state=...): 'S2_GGA_PW' | 'S3_GGA44' -> FastStore (fast=True) or packed98.StateStore (fast=False, engine98f's path);
'BF16' -> FastStore('BF16') (E-0100's Sb); anything else -> engine98f.build."""
import contextlib
import engine98f as EF
import packed98 as P
import state98f as SF


class EngineG(EF.EngineF):
    def __init__(s, model, specs_of, state_store=None, capture=False, graph=True):
        super().__init__(model, specs_of, state_store=state_store, capture=capture, graph=graph)
        s.use_graph = bool(graph) and not capture and (state_store is None or getattr(state_store, 'graph_ok', False))

    def can_compact(s):
        st = s.state_store
        return st is None or getattr(st, 'movable', False) or super().can_compact()


def build(model, tok, att, label, kv_pick, state, capture=False, check=False, graph=True, fast=True):
    import gen98 as G98
    import score98 as S8
    if not fast or state not in ('S2_GGA_PW', 'S3_GGA44', 'BF16'):
        return EF.build(model, tok, att, label, kv_pick, state, capture=capture, check=check, graph=graph)
    if label == 'U16': specs_of = lambda L: S8.specs_static(att, [16] * len(att), [16] * len(att))
    else: specs_of = lambda L: G98.kv_specs(label, kv_pick, att, L)
    ctx = contextlib.nullcontext
    if state == 'BF16':
        st = SF.FastStore(model, 'BF16', check=check)
    else:
        method = G98.S98.make_method(state, model, tok); st = SF.FastStore(model, state, method=method, check=check)
        import statequant as sq
        ctx = lambda: sq.apply(model, method)
    eng = EngineG(model, specs_of, state_store=st, capture=capture, graph=graph)
    if state == 'BF16': st.eng_rec = eng.rec
    else: P.attach_state(eng, st)
    assert len(eng.rec) == len(st.gdn)
    eng.gdn = 0
    return eng, ctx
