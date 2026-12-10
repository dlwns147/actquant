"""E-0093 step 14: engine93sw = engine93sp3 with packed W{2,3,4} g128 linears (k93w4.WQLinear) in the decode step.
Only change vs engine93sp3: the captured decode body runs with k93w4.ON['decode'] = True, so every q / k / v / o / gate / up / down
projection of the 32-row decode step goes through the pinned-tile packed GEMM `k93w4.wmm`. Prefill and the deferred-mask re-run
(any other row count, or outside the body) use the bitwise fake weight through F.linear, exactly as engine93sp3. lm_head, embedding
and norms stay bf16.

    with k93w4.capture() as cap: model = ev.sample(arch)
    info = k93w4.attach(model, cap.rec, keep_fake=False)     # asserts the packed codes rebuild every fake weight bitwise
    eng = engine93sw.Engine(model)                            # same API as engine93sp3.Engine
"""
import k93w4 as W
import engine93sp3 as SP3


class Engine(SP3.Engine):
    def _body(s, r0, tok, ln):
        W.ON['decode'] = True
        try:
            return super()._body(r0, tok, ln)
        finally:
            W.ON['decode'] = False


def build(cfgname, keep_fake):
    """ev + model for an E85 cfg name with WQLinear swapped in; returns (ev, cfg, model, info)."""
    import torch, engine85 as E85
    ev, cfg = E85.build_ev()
    with W.capture() as cap:
        model = ev.sample(E85.arch_of(cfgname, cfg['linear']))
    ev.awq_tm.master = None; ev.awq_tm = None
    info = W.attach(model, cap.rec, keep_fake=keep_fake); del cap; torch.cuda.empty_cache()
    return ev, cfg, model, info


def weight_bytes(model):
    """bytes of the packed linears and of every other parameter / buffer still on the GPU (bf16 embed, lm_head, norms)."""
    pk = sum(m.nbytes() for m in model.modules() if isinstance(m, W.WQLinear))
    fk = sum(m.fake.numel() * 2 for m in model.modules() if isinstance(m, W.WQLinear) and m.fake is not None)
    seen, other = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen: continue
        seen.add(t.data_ptr()); other += t.numel() * t.element_size()
    return dict(packed_linears=pk, fake_linears_kept=fk, other_params=other, total=pk + fk + other)
