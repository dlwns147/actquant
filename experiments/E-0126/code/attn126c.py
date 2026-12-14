"""E-0126 p8 step 2: CUDA C++ split-attention for the packed KIVI-g128 arena (replaces engine98t._attn_split_t / kvh126._attn_split_h).
Design (see report "probe p8"): one CTA = (row, kv head, SPL = 512 * NWARP tokens); each warp owns 512 tokens.
 K phase: lane = 16 tokens (one packed word at w = 2), loops the 256 channels d with all loads of 8 channels issued before use (register-level software
          pipelining); the dequant is folded: s[t] = sum_d (q[d] * s_d) * code[d, t] + sum_d q[d] * mn_d  (per 128-token scale group, uniform in the lane's 16 tokens).
 V phase: lane = (token parity, 16-channel unit); acc[r][d] += (p[t,r] * s_{t,g}) * code[t, d] and bias += p * mn_{t,g}.
 Output per CTA: (m, l, o) partial exactly as the Triton kernel (merge kernel unchanged). Widths 2 / 3 / 4 / 8 / 16 for K and V, uniform layout (META widths) and per-head layout (HT).
Numerics: dequantised values are NOT rounded to bf16 before the dot (folded form, fp32 FMA); D-081 tolerance, oracle = attn output vs the Triton path.
  python attn126c.py bench [done=12000] [wk=2] [wv=2]      microbench + oracle vs attend_arena_t (env E93_MF=512 E98_KVG=128)"""
import os, sys
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;
#define D 256
#define R 4
#define G 128
#define DB 8
#define TB 4

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }

template <int W> struct NWd { static constexpr int v = (W == 2) ? 1 : (W == 4) ? 2 : (W == 8) ? 4 : (W == 3) ? 2 : 8; };

// ---------------- K phase: scores of 16 tokens (t0 .. t0 + 15) for 4 heads, all 256 channels
template <int W>
__device__ __forceinline__ void kphase(const int* __restrict__ kc, const bf16* __restrict__ kmx, const bf16* __restrict__ kmn, const bf16* __restrict__ kraw,
                                       int T, int t0, float inv, const float4* qs4, float acc[R][16], float bias[R]) {
    constexpr int NW = NWd<W>::v;
    const int TW = T * W / 32, Tg = T / G;
    const int grp = t0 >> 7;
    #pragma unroll
    for (int r = 0; r < R; r++) { bias[r] = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) acc[r][i] = 0.f; }
    for (int d0 = 0; d0 < D; d0 += DB) {
        uint32_t w[DB][NW]; float mx[DB], mn[DB];
        #pragma unroll
        for (int j = 0; j < DB; j++) {
            const int d = d0 + j;
            if (W == 16) {
                const uint32_t* p = (const uint32_t*)(kraw + (size_t)d * T + t0);
                #pragma unroll
                for (int k = 0; k < NW; k++) w[j][k] = __ldg(p + k);
            } else {
                if (W == 2) w[j][0] = __ldg((const uint32_t*)kc + (size_t)d * TW + (t0 >> 4));
                else if (W == 4) { w[j][0] = __ldg((const uint32_t*)kc + (size_t)d * TW + (t0 >> 3)); w[j][1] = __ldg((const uint32_t*)kc + (size_t)d * TW + (t0 >> 3) + 1); }
                else if (W == 8) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) w[j][k] = __ldg((const uint32_t*)kc + (size_t)d * TW + (t0 >> 2) + k);
                } else { const int g = t0 >> 5, hf = (t0 >> 4) & 1;
                    w[j][0] = __ldg((const uint32_t*)kc + (size_t)d * TW + 3 * g + hf); w[j][1] = __ldg((const uint32_t*)kc + (size_t)d * TW + 3 * g + 2); }
                mx[j] = bf2f(kmx[(size_t)d * Tg + grp]); mn[j] = bf2f(kmn[(size_t)d * Tg + grp]);
            }
        }
        #pragma unroll
        for (int j = 0; j < DB; j++) {
            const float4 q = qs4[d0 + j];
            float s, m;
            if (W == 16) { s = 1.f; m = 0.f; } else { s = fmaxf((mx[j] - mn[j]) * inv, 1e-10f); m = mn[j]; }
            const float qs[R] = {q.x * s, q.y * s, q.z * s, q.w * s};
            bias[0] = fmaf(q.x, m, bias[0]); bias[1] = fmaf(q.y, m, bias[1]); bias[2] = fmaf(q.z, m, bias[2]); bias[3] = fmaf(q.w, m, bias[3]);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float c;
                if (W == 2) c = (float)((w[j][0] >> (2 * i)) & 3u);
                else if (W == 4) c = (float)((w[j][i >> 3] >> (4 * (i & 7))) & 15u);
                else if (W == 8) c = (float)((w[j][i >> 2] >> (8 * (i & 3))) & 255u);
                else if (W == 3) { const int hf = (t0 >> 4) & 1; c = (float)(((w[j][0] >> (2 * i)) & 3u) | (((w[j][1] >> (16 * hf + i)) & 1u) << 2)); }
                else c = __uint_as_float((w[j][i >> 1] << (16 * (1 - (i & 1)))) & 0xffff0000u) ;
                #pragma unroll
                for (int r = 0; r < R; r++) acc[r][i] = fmaf(qs[r], c, acc[r][i]);
            }
        }
    }
}

// ---------------- V phase: out[r][i] (channels 16u + i), bsum[r]; tokens tok0 + ts, +2, ...
template <int W>
__device__ __forceinline__ void vphase(const int* __restrict__ vc, const bf16* __restrict__ vmx, const bf16* __restrict__ vmn, const bf16* __restrict__ vraw,
                                       int T, int tile0, int ntok, int ts, int u, float inv, const float4* p4, float out[R][16], float bsum[R]) {
    constexpr int NW = NWd<W>::v;
    const int DW = D * W / 32, NG = D / G;
    #pragma unroll
    for (int r = 0; r < R; r++) { bsum[r] = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) out[r][i] = 0.f; }
    for (int tt = 0; tt < ntok; tt += 2 * TB) {
        uint32_t w[TB][NW]; float mx[TB], mn[TB]; float4 p[TB];
        #pragma unroll
        for (int j = 0; j < TB; j++) {
            const int lt = tt + 2 * j + ts; const bool ok = lt < ntok; const int t = tile0 + (ok ? lt : 0);
            p[j] = ok ? p4[lt] : make_float4(0.f, 0.f, 0.f, 0.f);
            if (W == 16) {
                const uint32_t* pp = (const uint32_t*)(vraw + (size_t)t * D + 16 * u);
                #pragma unroll
                for (int k = 0; k < NW; k++) w[j][k] = __ldg(pp + k);
            } else {
                const uint32_t* base = (const uint32_t*)vc + (size_t)t * DW;
                if (W == 2) w[j][0] = __ldg(base + u);
                else if (W == 4) { w[j][0] = __ldg(base + 2 * u); w[j][1] = __ldg(base + 2 * u + 1); }
                else if (W == 8) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) w[j][k] = __ldg(base + 4 * u + k);
                } else { const int g = u >> 1, hf = u & 1; w[j][0] = __ldg(base + 3 * g + hf); w[j][1] = __ldg(base + 3 * g + 2); }
                mx[j] = bf2f(vmx[(size_t)t * NG + (u >> 3)]); mn[j] = bf2f(vmn[(size_t)t * NG + (u >> 3)]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TB; j++) {
            float s, m;
            if (W == 16) { s = 1.f; m = 0.f; } else { s = fmaxf((mx[j] - mn[j]) * inv, 1e-10f); m = mn[j]; }
            const float a[R] = {p[j].x * s, p[j].y * s, p[j].z * s, p[j].w * s};
            bsum[0] = fmaf(p[j].x, m, bsum[0]); bsum[1] = fmaf(p[j].y, m, bsum[1]); bsum[2] = fmaf(p[j].z, m, bsum[2]); bsum[3] = fmaf(p[j].w, m, bsum[3]);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float c;
                if (W == 2) c = (float)((w[j][0] >> (2 * i)) & 3u);
                else if (W == 4) c = (float)((w[j][i >> 3] >> (4 * (i & 7))) & 15u);
                else if (W == 8) c = (float)((w[j][i >> 2] >> (8 * (i & 3))) & 255u);
                else if (W == 3) { const int hf = u & 1; c = (float)(((w[j][0] >> (2 * i)) & 3u) | (((w[j][1] >> (16 * hf + i)) & 1u) << 2)); }
                else c = __uint_as_float((w[j][i >> 1] << (16 * (1 - (i & 1)))) & 0xffff0000u);
                #pragma unroll
                for (int r = 0; r < R; r++) out[r][i] = fmaf(a[r], c, out[r][i]);
            }
        }
    }
}

template <int WK> __device__ __forceinline__ void kdisp(int wk, const int* kc, const bf16* kmx, const bf16* kmn, const bf16* kraw, int T, int t0, float inv, const float4* qs4, float acc[R][16], float bias[R]) {
    kphase<WK>(kc, kmx, kmn, kraw, T, t0, inv, qs4, acc, bias);
}

template <int NWARP>
__global__ void __launch_bounds__(NWARP * 32) attn_split(const float* __restrict__ Qp, const int* __restrict__ AK, const int* __restrict__ AV, const int* __restrict__ META,
                                                         const int* __restrict__ HT, const int64_t* __restrict__ DONE, float* __restrict__ MO, float* __restrict__ LO, float* __restrict__ OO,
                                                         long rowk, long rowv, float scale, float i2, float i3, float i4, float i8, int NST, int NKV) {
    constexpr int SPL = 512 * NWARP;
    __shared__ float4 qs4[D];
    __shared__ float4 p4[NWARP][512];
    __shared__ float mw[NWARP][R], lw[NWARP][R];
    const int pid = blockIdx.x, sp = blockIdx.y;
    const int r = pid / NKV, h = pid % NKV;
    const int done = (int)DONE[r];
    if (sp * SPL >= done) return;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    // layout resolution
    int wk = META[r * 3], wv = META[r * 3 + 1]; const int T = META[r * 3 + 2];
    long kb = (long)r * rowk, vb = (long)r * rowv; int nk = NKV, hh = h;
    if (wk < 0) { wk = HT[h * 4]; wv = HT[h * 4 + 1]; kb += HT[h * 4 + 2]; vb += HT[h * 4 + 3]; nk = 1; hh = 0; }
    const int Tg = T / G, NG = D / G;
    const int* kc = AK + kb + (long)hh * D * (T * wk / 32);
    const bf16* kmxb = (const bf16*)(AK + kb) + (long)nk * D * T * wk / 16 + (long)hh * D * Tg;
    const bf16* kmn = kmxb + (long)nk * D * Tg;
    const bf16* kraw = (const bf16*)(AK + kb) + (long)hh * D * T;
    const int* vc = AV + vb + (long)hh * T * (D * wv / 32);
    const bf16* vmxb = (const bf16*)(AV + vb) + (long)nk * D * T * wv / 16 + (long)hh * T * NG;
    const bf16* vmn = vmxb + (long)nk * T * NG;
    const bf16* vraw = (const bf16*)(AV + vb) + (long)hh * T * D;
    const float ik = wk == 2 ? i2 : wk == 3 ? i3 : wk == 4 ? i4 : i8, iv = wv == 2 ? i2 : wv == 3 ? i3 : wv == 4 ? i4 : i8;
    for (int d = tid; d < D; d += NWARP * 32) {
        qs4[d] = make_float4(Qp[((long)pid * R + 0) * D + d], Qp[((long)pid * R + 1) * D + d], Qp[((long)pid * R + 2) * D + d], Qp[((long)pid * R + 3) * D + d]);
    }
    __syncthreads();
    const int tile0 = sp * SPL + wp * 512;
    float m_w[R], l_w[R];
    float o[R][16], bs[R];
    const int ntok = max(0, min(512, done - tile0));
    float* ow = (float*)&p4[0][0];       // reused after the V phase (see below): per-warp [R][D] partial needs 4 KB; p4[wp] is 8 KB
    if (ntok > 0) {
        {   // ---- K phase
            float acc[R][16], bias[R];
            const int t0 = tile0 + lane * 16; const bool val = (lane * 16) < ntok; const int t0c = val ? t0 : 0;
            if (wk == 2) kphase<2>(kc, kmxb, kmn, kraw, T, t0c, ik, qs4, acc, bias);
            else if (wk == 3) kphase<3>(kc, kmxb, kmn, kraw, T, t0c, ik, qs4, acc, bias);
            else if (wk == 4) kphase<4>(kc, kmxb, kmn, kraw, T, t0c, ik, qs4, acc, bias);
            else if (wk == 8) kphase<8>(kc, kmxb, kmn, kraw, T, t0c, ik, qs4, acc, bias);
            else kphase<16>(kc, kmxb, kmn, kraw, T, t0c, ik, qs4, acc, bias);
            float mx[R];
            #pragma unroll
            for (int q = 0; q < R; q++) mx[q] = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const bool ok = (lane * 16 + i) < ntok;
                #pragma unroll
                for (int q = 0; q < R; q++) { acc[q][i] = ok ? (acc[q][i] + bias[q]) * scale : -INFINITY; mx[q] = fmaxf(mx[q], acc[q][i]); }
            }
            #pragma unroll
            for (int q = 0; q < R; q++)
                #pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) mx[q] = fmaxf(mx[q], __shfl_xor_sync(0xffffffffu, mx[q], o2));
            float ls[R] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float e[R];
                #pragma unroll
                for (int q = 0; q < R; q++) { e[q] = expf(acc[q][i] - mx[q]); ls[q] += e[q]; }
                p4[wp][lane * 16 + i] = make_float4(e[0], e[1], e[2], e[3]);
            }
            #pragma unroll
            for (int q = 0; q < R; q++) {
                #pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) ls[q] += __shfl_xor_sync(0xffffffffu, ls[q], o2);
                m_w[q] = mx[q]; l_w[q] = ls[q];
            }
        }
        __syncwarp();
        const int ts = lane >> 4, u = lane & 15;
        if (wv == 2) vphase<2>(vc, vmxb, vmn, vraw, T, tile0, ntok, ts, u, iv, p4[wp], o, bs);
        else if (wv == 3) vphase<3>(vc, vmxb, vmn, vraw, T, tile0, ntok, ts, u, iv, p4[wp], o, bs);
        else if (wv == 4) vphase<4>(vc, vmxb, vmn, vraw, T, tile0, ntok, ts, u, iv, p4[wp], o, bs);
        else if (wv == 8) vphase<8>(vc, vmxb, vmn, vraw, T, tile0, ntok, ts, u, iv, p4[wp], o, bs);
        else vphase<16>(vc, vmxb, vmn, vraw, T, tile0, ntok, ts, u, iv, p4[wp], o, bs);
        #pragma unroll
        for (int q = 0; q < R; q++) {
            bs[q] += __shfl_xor_sync(0xffffffffu, bs[q], 16);
            #pragma unroll
            for (int i = 0; i < 16; i++) o[q][i] += __shfl_xor_sync(0xffffffffu, o[q][i], 16);
        }
        __syncwarp();
        if (lane < 16) {          // write the warp partial over its own p4 buffer (all reads of p4[wp] are done)
            #pragma unroll
            for (int q = 0; q < R; q++)
                #pragma unroll
                for (int i = 0; i < 16; i += 4)
                    *(float4*)(ow + wp * 2048 + q * D + 16 * lane + i) = make_float4(o[q][i] + bs[q], o[q][i + 1] + bs[q], o[q][i + 2] + bs[q], o[q][i + 3] + bs[q]);
        }
        if (lane == 0) {
            #pragma unroll
            for (int q = 0; q < R; q++) { mw[wp][q] = m_w[q]; lw[wp][q] = l_w[q]; }
        }
    } else if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < R; q++) { mw[wp][q] = -INFINITY; lw[wp][q] = 0.f; }
    }
    __syncthreads();
    float M[R], L[R], fw[NWARP][R];
    #pragma unroll
    for (int q = 0; q < R; q++) {
        M[q] = -INFINITY;
        #pragma unroll
        for (int x = 0; x < NWARP; x++) M[q] = fmaxf(M[q], mw[x][q]);
        L[q] = 0.f;
        #pragma unroll
        for (int x = 0; x < NWARP; x++) { fw[x][q] = (mw[x][q] == -INFINITY) ? 0.f : expf(mw[x][q] - M[q]); L[q] += fw[x][q] * lw[x][q]; }
    }
    const long ob = ((long)pid * NST + sp) * 16;
    if (tid < R) { MO[ob + tid] = M[tid]; LO[ob + tid] = L[tid]; }
    for (int idx = tid; idx < R * D; idx += NWARP * 32) {
        const int q = idx / D, d = idx % D; float a = 0.f;
        #pragma unroll
        for (int x = 0; x < NWARP; x++) if (fw[x][q] != 0.f) a += fw[x][q] * ow[x * 2048 + idx];
        OO[(ob + q) * D + d] = a;
    }
}

void attn_split_launch(torch::Tensor q, torch::Tensor ak, torch::Tensor av, torch::Tensor meta, torch::Tensor ht, torch::Tensor done, torch::Tensor MO, torch::Tensor LO, torch::Tensor OO,
                       int64_t rowk, int64_t rowv, double scale, double i2, double i3, double i4, double i8, int64_t nst, int64_t nkv, int64_t nsp, int64_t nwarp) {
    const int rows = q.size(0);
    dim3 grid(rows * nkv, nsp);
    auto st = at::cuda::getCurrentCUDAStream();
    #define L(NWP) attn_split<NWP><<<grid, NWP * 32, 0, st>>>((const float*)q.data_ptr(), (const int*)ak.data_ptr(), (const int*)av.data_ptr(), (const int*)meta.data_ptr(), \
        (const int*)(ht.numel() ? ht.data_ptr() : nullptr), (const int64_t*)done.data_ptr(), (float*)MO.data_ptr(), (float*)LO.data_ptr(), (float*)OO.data_ptr(), \
        rowk, rowv, (float)scale, (float)i2, (float)i3, (float)i4, (float)i8, (int)nst, (int)nkv)
    if (nwarp == 2) L(2); else L(4);
}
'''
CPP = r'''void attn_split_launch(torch::Tensor q, torch::Tensor ak, torch::Tensor av, torch::Tensor meta, torch::Tensor ht, torch::Tensor done, torch::Tensor MO, torch::Tensor LO, torch::Tensor OO,
                       int64_t rowk, int64_t rowv, double scale, double i2, double i3, double i4, double i8, int64_t nst, int64_t nkv, int64_t nsp, int64_t nwarp);'''
_mod = None
NWARP = int(os.environ.get('E126_ATTC_NW', '4'))


def mod():
    global _mod
    if _mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '12.0')
        _mod = load_inline('attn126c_ext', cpp_sources=CPP, cuda_sources=CU, functions=['attn_split_launch'], extra_cuda_cflags=['-O3', '-lineinfo'],
                           build_directory=_bd(), verbose=False)
    return _mod


def _bd():
    d = os.environ.get('E126_EXTDIR', '/tmp/attn126c_ext') + f'_{os.getpid() if os.environ.get("E126_EXT_PRIVATE") else "s"}'
    os.makedirs(d, exist_ok=True); return d


def attend_arena_c(qr, Ly, meta, done, lens, scaling, nsp_in):
    import engine98t as ET, engine98f as EF, engine98j as EJ
    MF_, Hh, Dd = qr.shape; nkv = Ly.nkv; R_ = Hh // nkv; RP = 16; WR = Ly.wk.shape[2]; G = EJ.KVG; PART = EJ.RING_PART
    assert R_ == 4 and Dd == 256 and G == 128 and WR == 2 * G and WR % PART == 0
    SPL = 512 * NWARP; nsp = (nsp_in * EF.SPLIT + SPL - 1) // SPL
    qf = qr.contiguous(); nrp = WR // PART; nst = nsp + nrp
    MO = torch.empty(MF_ * nkv * nst * RP, device=qr.device, dtype=torch.float32); LO = torch.empty_like(MO)
    OO = torch.empty(MF_ * nkv * nst * RP, Dd, device=qr.device, dtype=torch.float32)
    ak, av = Ly.ak, Ly.av
    ht = getattr(Ly, 'HT', None) if getattr(Ly, 'ph', None) is not None else None
    if ht is None: ht = torch.empty(0, dtype=torch.int32, device=qr.device)
    mod().attn_split_launch(qf, ak.view(torch.int32), av.view(torch.int32), meta, ht, done, MO, LO, OO, ak.shape[1] // 4, av.shape[1] // 4, float(scaling),
                            float(EF._INV[2]), float(EF._INV[3]), float(EF._INV[4]), float(EF._INV[8]), nst, nkv, nsp, NWARP)
    ET._attn_ring_t[(MF_ * nkv, nrp)](qf, Ly.wk, Ly.wv, done, lens, MO, LO, OO, float(scaling), nsp, nst,
                                      NKV=nkv, D=Dd, R=R_, RP=RP, BT=32, WR=WR, PART=PART, PREC=ET.PREC, num_warps=4, num_stages=1, enable_fp_fusion=False)
    out = torch.empty(MF_, Hh, Dd, device=qr.device, dtype=torch.float32)
    EJ._attn_merge_j[(MF_ * nkv,)](MO, LO, OO, done, out, nsp, nst, NRP=nrp, NKV=nkv, D=Dd, R=R_, RP=RP, SPL=SPL, num_warps=4, enable_fp_fusion=False)
    return out


def install():
    import engine98i as EI
    EI.attend_arena_i = attend_arena_c


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'bench':
    os.environ.setdefault('E93_MF', '512'); os.environ.setdefault('E98_KVG', '128')
    import engine98y                       # noqa: F401
    import engine98t as ET, engine98f as EF, packed98 as P
    import types
    done_n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    wk = int(sys.argv[3]) if len(sys.argv) > 3 else 2; wv = int(sys.argv[4]) if len(sys.argv) > 4 else wk
    MF, nkv, D_, Tc, R_ = P.MF, 4, 256, 16384, 4
    dev = 'cuda'; torch.manual_seed(0)
    e = types.SimpleNamespace(probe={0: dict(kind='static', bk=wk, bv=wv)}, nkv=nkv, hd=D_, dev=dev, capture=None)
    Ly = P.ArenaLayer(e, 0, Tc)
    for a in (Ly.ak, Ly.av): a.copy_(torch.randint(0, 256, a.shape, dtype=torch.uint8, device=dev))
    for role, w in (('K', wk), ('V', wv)):
        if w == 16: continue
        for r in range(MF):
            c, mx, mn = Ly.view(r, role, w, Tc)
            if os.environ.get('E126_EXACT') == '1': mx.fill_(2 ** w - 1); mn.zero_()      # scale 1.0, zero 0: dequant exact in bf16 -> kernels must agree to fp32 noise
            else: mx.copy_(torch.rand(mx.shape, device=dev).to(torch.bfloat16) + 1); mn.copy_(-torch.rand(mn.shape, device=dev).to(torch.bfloat16))
    if wk == 16 or wv == 16:
        for a, w in ((Ly.ak, wk), (Ly.av, wv)):
            if w == 16:
                b = a.view(torch.bfloat16)
                for r0 in range(0, b.shape[0], 16): b[r0:r0 + 16].copy_((torch.randn(b[r0:r0 + 16].shape, device=dev) * 0.5).to(torch.bfloat16))
    q = torch.randn(MF, nkv * R_, D_, device=dev)
    dn = torch.full((MF,), done_n, dtype=torch.long, device=dev) - torch.randint(0, 256, (MF,), device=dev)
    ln = dn - 1
    meta = torch.tensor([[wk, wv, Tc]] * MF, dtype=torch.int32, device=dev)
    nsp0 = (Tc + EF.SPLIT - 1) // EF.SPLIT
    f_ref = lambda: ET.attend_arena_t(q, Ly, meta, dn, ln, 0.0625, nsp0)
    f_new = lambda: attend_arena_c(q, Ly, meta, dn, ln, 0.0625, nsp0)
    def tm(f):
        f(); torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); t = torch.cuda.Event(enable_timing=True); s.record()
        for _ in range(10): f()
        t.record(); torch.cuda.synchronize(); return s.elapsed_time(t) / 10
    ref = f_ref(); new = f_new(); torch.cuda.synchronize()
    if wk != 16 and wv != 16:         # fp64 reference (bf16-rounded dequant as the Triton path) for rows 0-2
        eT = []; eC = []
        for r0 in range(3):
            n = int(dn[r0]); K = Ly.get(r0, 'K', wk, Tc, n).double(); V = Ly.get(r0, 'V', wv, Tc, n).double()
            qq = q[r0].double().view(nkv, R_, D_); pr = torch.softmax(qq @ K.transpose(1, 2) * 0.0625, -1); o64 = (pr @ V).reshape(nkv * R_, D_)
            eT.append(float((ref[r0].double() - o64).abs().max())); eC.append(float((new[r0].double() - o64).abs().max()))
        print(f'fp64-ref max|err| rows0-2: triton {max(eT):.2e}  cuda {max(eC):.2e}   (|out| max {float(o64.abs().max()):.2e})', flush=True)
    err = (new - ref).abs(); rel = float(err.max() / ref.abs().max())
    print(f'wk{wk} wv{wv} done~{done_n}: triton {tm(f_ref):.3f} ms | cuda NW{NWARP} {tm(f_new):.3f} ms | max|diff| {float(err.max()):.2e} rel-to-max {rel:.2e} mean|diff| {float(err.mean()):.2e}', flush=True)
