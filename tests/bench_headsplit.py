"""B1 hardware check (PROJECT.md 11-22 'BREAKTHROUGH CANDIDATES' B1): is head-level protection of retrieval heads as fast as layer-wise
mixed precision at decode? Packed GEMV kernel = kivi_gemv.gemv_forward_cuda (the repo's low-bit GEMV, group 64 along the input dim).
Per Qwen3-8B attention projection at batch 1 (decode), CUDA-event timing, 200 warm-up + 2000 timed calls, eager and CUDA-graph:
  uniform      : one GEMV over the whole matrix at 2 bits                        (layer-wise mixed precision, the baseline)
  two-block    : protected head rows at 4 bits + the rest at 2 bits, 2 GEMVs, outputs concatenated (q / k / v); split-K for o (sum)
  layer 4-bit  : the whole matrix at 4 bits                                       (the layer-wise way to protect the same heads)
Protected heads per layer: 1, 2, 4 (of 32 query heads; k / v: 1 of 8 KV heads). Prints us per call and the overhead of two-block vs uniform."""
import os, sys, json
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'quant', 'kivi_utils'))
import kivi_gemv
from new_pack import pack_tensor

GS = 64; dev = 'cuda'


def packed(oc, ic, bit):
    w = torch.randn(oc, ic, device=dev, dtype=torch.float16).view(oc, ic // GS, GS)
    mx, mn = w.amax(2), w.amin(2); sc = (mx - mn) / (2 ** bit - 1)
    q = ((w - mn[..., None]) / sc[..., None]).clamp_(0, 2 ** bit - 1).round_().to(torch.int32).view(oc, ic)
    return pack_tensor(q, bit, 1), sc.contiguous(), mn.contiguous()


def timeit(fn, n=2000, warm=200, graph=False):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    if graph:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): fn()
        torch.cuda.current_stream().wait_stream(s); g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        run = g.replay
    else:
        run = fn
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): run()
    b.record(); torch.cuda.synchronize(); return 1000 * a.elapsed_time(b) / n


def main():
    H, HQ, HKV, D = 4096, 32, 8, 128          # Qwen3-8B
    shapes = {'q_proj': (HQ * D, H), 'k_proj': (HKV * D, H), 'v_proj': (HKV * D, H), 'o_proj': (H, HQ * D)}
    out = {'gpu': torch.cuda.get_device_name(0)}
    print(out['gpu'], flush=True)
    for name, (oc, ic) in shapes.items():
        for nprot in (1, 2, 4):
            if name in ('k_proj', 'v_proj') and nprot > 1: continue
            r = {}
            x = torch.randn(1, ic, device=dev, dtype=torch.float16)
            U = packed(oc, ic, 2); F4 = packed(oc, ic, 4)
            if name != 'o_proj':                   # protected = output rows of the head(s)
                p = nprot * D
                P4 = packed(p, ic, 4); R2 = packed(oc - p, ic, 2)
                two = lambda: torch.cat([kivi_gemv.gemv_forward_cuda(x, P4[0], P4[1], P4[2], 4, GS), kivi_gemv.gemv_forward_cuda(x, R2[0], R2[1], R2[2], 2, GS)], 1)
            else:                                   # protected = input columns of the head(s): split-K, outputs summed
                p = nprot * D
                P4 = packed(oc, p, 4); R2 = packed(oc, ic - p, 2); xa, xb = x[:, :p].contiguous(), x[:, p:].contiguous()
                two = lambda: kivi_gemv.gemv_forward_cuda(xa, P4[0], P4[1], P4[2], 4, GS) + kivi_gemv.gemv_forward_cuda(xb, R2[0], R2[1], R2[2], 2, GS)
            uni = lambda: kivi_gemv.gemv_forward_cuda(x, U[0], U[1], U[2], 2, GS)
            l4 = lambda: kivi_gemv.gemv_forward_cuda(x, F4[0], F4[1], F4[2], 4, GS)
            for g in (False, True):
                t = {k: timeit(f, graph=g) for k, f in (('uniform2', uni), ('two_block', two), ('layer4', l4))}
                r['graph' if g else 'eager'] = t
                print(f"{name:7s} protect {nprot} head(s) {'graph' if g else 'eager'}: uniform-2b {t['uniform2']:.2f} us | two-block {t['two_block']:.2f} us "
                      f"(+{100 * (t['two_block'] / t['uniform2'] - 1):.0f} %) | layer-4b {t['layer4']:.2f} us (+{100 * (t['layer4'] / t['uniform2'] - 1):.0f} %)", flush=True)
            out[f'{name}_{nprot}'] = r
    os.makedirs('save/bench', exist_ok=True); json.dump(out, open('save/bench/headsplit.json', 'w'), indent=1); print('-> save/bench/headsplit.json')


if __name__ == '__main__':
    main()
