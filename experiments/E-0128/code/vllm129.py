"""E-0128 p9 (c): joint length schedule, KV half. Imports vllm121 (static per-unit widths 'M') and replaces the chunk-row kernel by _kvq_sched: the widths of a row are
QMS[phase(e)] where phase(e) = (e > T1) + (e > T2) + (e > T3) and e = the row's sequence length after this chunk (same rule as the PK stages of vllm111 _stage); when the phase
changed since the row's previous chunk (phase(s) != phase(e)) every coded group g < hi is re-coded at the new widths from its stored values (= PM-KVQ's demotion re-code, one way:
widths never increase). Chunk rows only (ql > 1, MODE 1) = the strided harness; decode rows (MODE 0) follow the _kvq_prog2 rule with the phase widths.
usage: vllm129.install_sched(T, Wp)  after vllm121.install('M', ...);  Wp[p][l][h][k] widths per phase."""
import torch
import triton
import triton.language as tl
import vllm111 as V
from vllm121 import _fq_group_kv
import vllm121 as X

SCH = dict(T=None, QMS=None, on=False)


@triton.jit
def _kvq_sched(Kc, Vc, BT, QSL, SL, NR, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, CNT, QMS, T1, T2, T3,
               MODE: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0); h = tl.program_id(1)
    nr = tl.load(NR)
    if r < nr:
        q0 = tl.load(QSL + r); q1 = tl.load(QSL + r + 1); ql = q1 - q0
        e = tl.load(SL + r); s = e - ql
        pn = (e > T1).to(tl.int32) + (e > T2).to(tl.int32) + (e > T3).to(tl.int32)
        po = (s > T1).to(tl.int32) + (s > T2).to(tl.int32) + (s > T3).to(tl.int32)
        qk = tl.load(QMS + pn * 8 + h * 2); qv = tl.load(QMS + pn * 8 + h * 2 + 1)
        if MODE == 0:
            if ql == 1:
                if (pn != po) & (s >= 2 * G):                      # phase change on a decode step: re-code every coded group at the new widths (decode rule of _kvq_prog2)
                    for g in range(0, s // G - 1):
                        _fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                elif (s % G == 0) & (s >= 2 * G):
                    _fq_group_kv(Kc, Vc, BT, r, s // G - 2, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
        else:
            if ql > 1:
                hi = (e - 1) // G - 1
                lo = 0
                if s > 0:
                    lo = tl.maximum((s - 1) // G - 1, 0)
                    if pn != po: lo = 0
                for g in range(lo, hi):
                    _fq_group_kv(Kc, Vc, BT, r, g, h, bt_stride, BS, sKb, sKt, sKh, sVb, sVt, sVh, qk, qv, G, D)
                    if h == 0: tl.atomic_add(CNT + 1, 1)


_prev_kv_fq = X.kv_fq


def kv_fq(impl, kv_cache, md, mode, nkv, D):
    if not SCH['on']: return _prev_kv_fq(impl, kv_cache, md, mode, nkv, D)
    K, Vv = V.kv_views(impl, kv_cache, nkv, D)
    qsl, sl, bt = md.query_start_loc, md.seq_lens, md.block_table
    R = sl.shape[0]; dev = kv_cache.device
    if dev not in V._CNT: V._CNT[dev] = (torch.zeros(3, dtype=torch.int64, device=dev), {})
    cnt, nrs = V._CNT[dev]
    if R not in nrs: nrs[R] = torch.tensor([R], dtype=torch.int32, device=dev)
    l = V._att_l(impl); qm = SCH['QMS'][l]
    T = SCH['T']
    _kvq_sched[(R, nkv)](K, Vv, bt, qsl, sl, nrs[R], bt.stride(0), K.shape[1], K.stride(0), K.stride(1), K.stride(2), Vv.stride(0), Vv.stride(1), Vv.stride(2),
                         cnt, qm, T[0], T[1], T[2], MODE=mode, G=V.KVG, D=D, num_warps=8, enable_fp_fusion=False)
    X.STATS['mix_post'] += 1


def set_sched(T, Wp):
    """Wp [P][8][4][2] widths (P = len(T) + 1 phases)."""
    SCH['T'] = [int(t) for t in T]; assert len(T) == 3 and len(Wp) == 4
    SCH['QMS'] = [(2.0 ** torch.tensor([Wp[p][l] for p in range(4)], dtype=torch.float32) - 1.0).cuda().contiguous() for l in range(8)]   # [4 phases, 4 heads, 2]
    SCH['on'] = True


def install_sched():
    V.kv_fq = kv_fq
