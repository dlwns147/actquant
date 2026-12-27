"""attn163.py (step 163): attention over pkv163's store, every 128-token block at its own width. CUDA C++ through load_inline, as attn126c.py (whose K / V phases these are); window and merge = the Triton kernels attn126c uses (joint144's KN['ring'], KN['merge']).
One CTA = (row, head, 2,048 tokens = 16 blocks), 4 warps; a warp takes one block after the other, so the width is one branch a block and warp-uniform. K phase: lane = 16 tokens x 64 channels, V phase: lane = 16 channels x 64 tokens. Partial softmax of a block is merged into the warp's (m, l, o), warps into the CTA's; output as attn126c's split.
One kernel, not one pass a width: every pass would walk the same table and need its own partial outputs (64 KiB a row and 2,048 tokens each), while the branch costs one jump in about 9,000 instructions of a block.
Signed code: value = ((y H) d) H, y = (step code + offset) scale, d = the block's signs, H = Hadamard / 16. So q . value = (((q H) d) H) . y: the query is turned once a block (8 stages, 4 heads: 8,192 additions against 131,072 multiply-adds of a phase) and the block's output is turned back the same way; nothing is decoded to a dense matrix.
Numbers: ROUND=1: 4 / 3 bit values are rounded to BF16 as the BF16 store holds them (product and sum rounded apart, as torch), so those blocks enter the dot products bit for bit as before; the signed code's values are not rounded (the BF16 store rounds them, 2^-9 relative a value)
ROUND=0: folded as attn126c. Only fp32 summation order differs otherwise."""
import os,hashlib
SPL=2048
HEAD=r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;
typedef __half half16;
__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float hf2f(half16 x) { return __half2float(x); }
__device__ __forceinline__ int f2i(float x) { return __float_as_int(x); }
__device__ __forceinline__ float i2f(int x) { return __int_as_float(x); }
#define STEP(x, inv, n) __fmul_rn(x, inv)      // torch on CUDA divides by a number as a product with its fp32 reciprocal (engine93hq.py); on the CPU it divides, so cpu163.py's build has x / n here
'''
BODY=r'''
#define D 256
#define R 4
#define PGW 4096L
#define DB 8
#define TB 4
#define NBC 16
#define NWP 4

// nearest BF16, ties to even
__device__ __forceinline__ float rbf(float x) { unsigned u = (unsigned)f2i(x); u += 0x7fffu + ((u >> 16) & 1u); return i2f((int)(u & 0xffff0000u)); }
// 1 / -1 by bit c of the sign words
__device__ __forceinline__ float sg1(const int* s, int c) { return (((unsigned)s[c >> 5] >> (c & 31)) & 1u) ? -1.f : 1.f; }

template <int W> __device__ __forceinline__ unsigned code(const uint32_t* w, int i, int hf) {
    if (W == 2) return (w[0] >> (2 * i)) & 3u;
    if (W == 4) return (w[i >> 3] >> (4 * (i & 7))) & 15u;
    return ((w[0] >> (2 * i)) & 3u) | (((w[1] >> (16 * hf + i)) & 1u) << 2);
}
// the one or two words of unit u (16 values) along the packed axis
template <int W> __device__ __forceinline__ void widx(int u, int& a, int& b) {
    if (W == 2) { a = u; b = u; } else if (W == 4) { a = 2 * u; b = 2 * u + 1; } else { a = 3 * (u >> 1) + (u & 1); b = 3 * (u >> 1) + 2; }
}

// K: 16 tokens 16 tg .. of one block against 4 queries, channels 64 part .. + 63
template <int W, bool RND> __device__ __forceinline__ void kblk(const int* __restrict__ ck, const short* __restrict__ sk, const int* e, int h, int tg, int part, float inv, const float4* q4, float acc[R][16], float bias[R]) {
    int a, b; widx<W>(tg, a, b);
    const uint32_t* A = (const uint32_t*)ck + (long)e[1 + (a >> 2)] * PGW + (long)h * D * 4 + (a & 3);
    const uint32_t* B = (const uint32_t*)ck + (long)e[1 + (b >> 2)] * PGW + (long)h * D * 4 + (b & 3);
    const short* S = sk + (long)e[5] * 2048 + h * D;
    #pragma unroll
    for (int r = 0; r < R; r++) { bias[r] = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) acc[r][i] = 0.f; }
    for (int d0 = part * 64; d0 < part * 64 + 64; d0 += DB) {
        uint32_t w[DB][2]; float s[DB], m[DB];
        #pragma unroll
        for (int j = 0; j < DB; j++) {
            const int d = d0 + j; w[j][0] = __ldg(A + 4 * d); if (W != 2) w[j][1] = __ldg(B + 4 * d);
            if (W == 2) { s[j] = hf2f(*(const half16*)(S + d)); m[j] = hf2f(*(const half16*)(S + 1024 + d)); }
            else { const float x = bf2f(*(const bf16*)(S + d)); m[j] = bf2f(*(const bf16*)(S + 1024 + d)); s[j] = fmaxf(STEP(__fadd_rn(x, -m[j]), inv, (1 << W) - 1), 1e-10f); }
        }
        #pragma unroll
        for (int j = 0; j < DB; j++) {
            const float4 q = q4[d0 + j]; const bool rn = RND && W != 2;
            const float qs[R] = {rn ? q.x : q.x * s[j], rn ? q.y : q.y * s[j], rn ? q.z : q.z * s[j], rn ? q.w : q.w * s[j]};
            if (!rn) { bias[0] = fmaf(q.x, m[j], bias[0]); bias[1] = fmaf(q.y, m[j], bias[1]); bias[2] = fmaf(q.z, m[j], bias[2]); bias[3] = fmaf(q.w, m[j], bias[3]); }
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float c = (float)code<W>(w[j], i, tg & 1); if (rn) c = rbf(__fadd_rn(__fmul_rn(c, s[j]), m[j]));
                #pragma unroll
                for (int r = 0; r < R; r++) acc[r][i] = fmaf(qs[r], c, acc[r][i]);
            }
        }
    }
}

// V: channels 16 u .. + 15 of tokens ts, ts + 2, .. of one block, weights p4
template <int W, bool RND> __device__ __forceinline__ void vblk(const int* __restrict__ cv, const short* __restrict__ sv, const int* e, int h, int ts, int u, float inv, const float4* p4, float out[R][16], float bs[R]) {
    int a, b; widx<W>(u, a, b);
    const uint32_t* A = (const uint32_t*)cv + (long)e[1 + (a >> 3)] * PGW + (long)h * 128 * 8 + (a & 7);
    const uint32_t* B = (const uint32_t*)cv + (long)e[1 + (b >> 3)] * PGW + (long)h * 128 * 8 + (b & 7);
    const short* S = sv + (long)e[5] * 2048;
    #pragma unroll
    for (int r = 0; r < R; r++) { bs[r] = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; i++) out[r][i] = 0.f; }
    for (int t0 = ts; t0 < 128; t0 += 2 * TB) {
        uint32_t w[TB][2]; float s[TB], m[TB]; float4 p[TB];
        #pragma unroll
        for (int j = 0; j < TB; j++) {
            const int t = t0 + 2 * j; p[j] = p4[t]; w[j][0] = __ldg(A + 8 * t); if (W != 2) w[j][1] = __ldg(B + 8 * t);
            if (W == 2) { s[j] = hf2f(*(const half16*)(S + h * 128 + t)); m[j] = hf2f(*(const half16*)(S + 512 + h * 128 + t)); }
            else { const int k = (h * 128 + t) * 2 + (u >> 3); const float x = bf2f(*(const bf16*)(S + k)); m[j] = bf2f(*(const bf16*)(S + 1024 + k)); s[j] = fmaxf(STEP(__fadd_rn(x, -m[j]), inv, (1 << W) - 1), 1e-10f); }
        }
        #pragma unroll
        for (int j = 0; j < TB; j++) {
            const bool rn = RND && W != 2;
            const float ps[R] = {rn ? p[j].x : p[j].x * s[j], rn ? p[j].y : p[j].y * s[j], rn ? p[j].z : p[j].z * s[j], rn ? p[j].w : p[j].w * s[j]};
            if (!rn) { bs[0] = fmaf(p[j].x, m[j], bs[0]); bs[1] = fmaf(p[j].y, m[j], bs[1]); bs[2] = fmaf(p[j].z, m[j], bs[2]); bs[3] = fmaf(p[j].w, m[j], bs[3]); }
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                float c = (float)code<W>(w[j], i, u & 1); if (rn) c = rbf(__fadd_rn(__fmul_rn(c, s[j]), m[j]));
                #pragma unroll
                for (int r = 0; r < R; r++) out[r][i] = fmaf(ps[r], c, out[r][i]);
            }
        }
    }
}

// Hadamard transform (not normalised) of 256 values: N in this lane (lowest index bits), the others across the lanes of the warp (bits BL of the lane number)
template <int N, int BL> __device__ __forceinline__ void wht(float x[R][N], int lane) {
    #pragma unroll
    for (int q = 0; q < R; q++) {
        #pragma unroll
        for (int k = 1; k < N; k <<= 1)
            #pragma unroll
            for (int i = 0; i < N; i++) if (!(i & k)) { const float a = x[q][i], b = x[q][i + k]; x[q][i] = a + b; x[q][i + k] = a - b; }
        #pragma unroll
        for (int k = 1; k < (1 << BL); k <<= 1)
            #pragma unroll
            for (int i = 0; i < N; i++) { const float b = __shfl_xor_sync(0xffffffffu, x[q][i], k); x[q][i] = (lane & k) ? b - x[q][i] : x[q][i] + b; }
    }
}

// QP, QW: queries [rows * NKV, R, D] in the engine's (rotated) basis and turned once more (= q H)
template <bool RND> __global__ void __launch_bounds__(NWP * 32) pkv_split(const float* __restrict__ QP, const float* __restrict__ QW, const int* __restrict__ CK, const int* __restrict__ CV, const short* __restrict__ SK, const short* __restrict__ SV,
        const short* __restrict__ XK, const int* __restrict__ TAB, const int* __restrict__ GK, const int* __restrict__ GV, const int64_t* __restrict__ DONE, float* __restrict__ MO, float* __restrict__ LO, float* __restrict__ OO, float scale, float i3, float i4, int NST, int NKV, int NB) {
    __shared__ float4 q4[D];
    __shared__ float4 w4[D];
    __shared__ float4 qs[NWP][D];            // signed block: its turned query; then the weights of the block (first 128)
    __shared__ float ow[NWP][R * D];
    __shared__ float mw[NWP][R], lw[NWP][R];
    const int pid = blockIdx.x, sp = blockIdx.y, r = pid / NKV, h = pid % NKV, nb = (int)(DONE[r] >> 7);
    if (sp * NBC >= nb) return;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    for (int d = tid; d < D; d += NWP * 32) {
        const float *a = QP + (long)pid * R * D + d, *b = QW + (long)pid * R * D + d;
        q4[d] = make_float4(a[0], a[D], a[2 * D], a[3 * D]); w4[d] = make_float4(b[0], b[D], b[2 * D], b[3 * D]);
    }
    __syncthreads();
    float mm[R], ll[R]; bool any = false;
    #pragma unroll
    for (int q = 0; q < R; q++) { mm[q] = -INFINITY; ll[q] = 0.f; }
    for (int bi = wp; bi < NBC; bi += NWP) {
        const int b = sp * NBC + bi; if (b >= nb) break;
        int e[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) e[k] = TAB[((long)r * NB + b) * 8 + k];
        const int w = e[0]; if (!w) continue;
        const bool sg = w == 2; const float inv = w == 3 ? i3 : i4;
        const float4* Q = q4;
        if (sg) {
            const int* G = GK + ((long)r * NB + b) * 8; float x[R][8];
            #pragma unroll
            for (int i = 0; i < 8; i++) { const int c = lane * 8 + i; const float4 v = w4[c]; const float s = sg1(G, c); x[0][i] = v.x * s; x[1][i] = v.y * s; x[2][i] = v.z * s; x[3][i] = v.w * s; }
            wht<8, 5>(x, lane);
            #pragma unroll
            for (int i = 0; i < 8; i++) qs[wp][lane * 8 + i] = make_float4(x[0][i] * .0625f, x[1][i] * .0625f, x[2][i] * .0625f, x[3][i] * .0625f);
            Q = qs[wp]; __syncwarp();
        }
        float mb[R], lb[R];
        {   // ---- K
            float acc[R][16], bias[R]; const int tg = lane >> 2, part = lane & 3;
            if (w == 2) kblk<2, RND>(CK, SK, e, h, tg, part, 0.f, Q, acc, bias); else if (w == 3) kblk<3, RND>(CK, SK, e, h, tg, part, inv, Q, acc, bias); else kblk<4, RND>(CK, SK, e, h, tg, part, inv, Q, acc, bias);
            __syncwarp();
            #pragma unroll
            for (int q = 0; q < R; q++) {
                #pragma unroll
                for (int k = 1; k < 4; k <<= 1) { bias[q] += __shfl_xor_sync(0xffffffffu, bias[q], k);
                    #pragma unroll
                    for (int i = 0; i < 16; i++) acc[q][i] += __shfl_xor_sync(0xffffffffu, acc[q][i], k); }
                mb[q] = -INFINITY;
            }
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const float c = sg ? hf2f(*(const half16*)(XK + (long)e[6] * 512 + h * 128 + tg * 16 + i)) * scale : scale;
                #pragma unroll
                for (int q = 0; q < R; q++) { acc[q][i] = (acc[q][i] + bias[q]) * c; mb[q] = fmaxf(mb[q], acc[q][i]); }
            }
            #pragma unroll
            for (int q = 0; q < R; q++) { lb[q] = 0.f;
                #pragma unroll
                for (int k = 4; k < 32; k <<= 1) mb[q] = fmaxf(mb[q], __shfl_xor_sync(0xffffffffu, mb[q], k)); }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int i = part * 4 + j; float x[R];
                #pragma unroll
                for (int q = 0; q < R; q++) { x[q] = 0.f;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) if (k == i) x[q] = acc[q][k];
                    x[q] = expf(x[q] - mb[q]); lb[q] += x[q]; }
                qs[wp][tg * 16 + i] = make_float4(x[0], x[1], x[2], x[3]);
            }
            #pragma unroll
            for (int q = 0; q < R; q++)
                #pragma unroll
                for (int k = 1; k < 32; k <<= 1) lb[q] += __shfl_xor_sync(0xffffffffu, lb[q], k);
        }
        __syncwarp();
        float o[R][16], bs[R]; const int ts = lane >> 4, u = lane & 15;
        if (w == 2) vblk<2, RND>(CV, SV, e, h, ts, u, 0.f, qs[wp], o, bs); else if (w == 3) vblk<3, RND>(CV, SV, e, h, ts, u, inv, qs[wp], o, bs); else vblk<4, RND>(CV, SV, e, h, ts, u, inv, qs[wp], o, bs);
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < R; q++) {
            bs[q] += __shfl_xor_sync(0xffffffffu, bs[q], 16);
            #pragma unroll
            for (int i = 0; i < 16; i++) o[q][i] += __shfl_xor_sync(0xffffffffu, o[q][i], 16) + bs[q];
        }
        if (sg) {
            const int* G = GV + ((long)r * NB + b) * 8;
            #pragma unroll
            for (int i = 0; i < 16; i++) { const float c = hf2f(*(const half16*)(SV + (long)e[5] * 2048 + 1024 + h * D + 16 * u + i));
                #pragma unroll
                for (int q = 0; q < R; q++) o[q][i] *= c; }
            wht<16, 4>(o, lane);
            #pragma unroll
            for (int i = 0; i < 16; i++) { const float s = sg1(G, 16 * u + i) * (1.f / 256.f);
                #pragma unroll
                for (int q = 0; q < R; q++) o[q][i] *= s; }
            wht<16, 4>(o, lane);
        }
        #pragma unroll
        for (int q = 0; q < R; q++) {
            const float M = fmaxf(mm[q], mb[q]), fo = any ? expf(mm[q] - M) : 0.f, fn = expf(mb[q] - M); mm[q] = M; ll[q] = ll[q] * fo + lb[q] * fn;
            if (lane < 16)
                #pragma unroll
                for (int i = 0; i < 16; i++) { float* x = &ow[wp][q * D + 16 * u + i]; *x = (any ? *x * fo : 0.f) + o[q][i] * fn; }
        }
        any = true; __syncwarp();
    }
    if (lane == 0)
        #pragma unroll
        for (int q = 0; q < R; q++) { mw[wp][q] = mm[q]; lw[wp][q] = ll[q]; }
    __syncthreads();
    float M[R], L[R], f[NWP][R];
    #pragma unroll
    for (int q = 0; q < R; q++) {
        M[q] = -INFINITY; L[q] = 0.f;
        #pragma unroll
        for (int x = 0; x < NWP; x++) M[q] = fmaxf(M[q], mw[x][q]);
        #pragma unroll
        for (int x = 0; x < NWP; x++) { f[x][q] = mw[x][q] == -INFINITY ? 0.f : expf(mw[x][q] - M[q]); L[q] += f[x][q] * lw[x][q]; }
    }
    const long ob = ((long)pid * NST + sp) * 16;
    if (tid < R) { MO[ob + tid] = M[tid]; LO[ob + tid] = L[tid]; }
    for (int i = tid; i < R * D; i += NWP * 32) {
        const int q = i / D; float a = 0.f;
        #pragma unroll
        for (int x = 0; x < NWP; x++) if (f[x][q] != 0.f) a += f[x][q] * ow[x][i];
        OO[ob * D + i] = a;
    }
}
'''
_A='torch::Tensor q, torch::Tensor qw, torch::Tensor ck, torch::Tensor cv, torch::Tensor sk, torch::Tensor sv, torch::Tensor xk, torch::Tensor tab, torch::Tensor gk, torch::Tensor gv, torch::Tensor done, torch::Tensor MO, torch::Tensor LO, torch::Tensor OO, double scale, double i3, double i4, int64_t nst, int64_t nkv, int64_t nb, int64_t nsp, int64_t rnd'
LAUNCH='void pkv_split_launch('+_A+r''') {
    dim3 grid(q.size(0) * nkv, nsp); auto st = at::cuda::getCurrentCUDAStream();
    #define L_(B) pkv_split<B><<<grid, NWP * 32, 0, st>>>((const float*)q.data_ptr(), (const float*)qw.data_ptr(), (const int*)ck.data_ptr(), (const int*)cv.data_ptr(), (const short*)sk.data_ptr(), (const short*)sv.data_ptr(), (const short*)xk.data_ptr(), \
        (const int*)tab.data_ptr(), (const int*)gk.data_ptr(), (const int*)gv.data_ptr(), (const int64_t*)done.data_ptr(), (float*)MO.data_ptr(), (float*)LO.data_ptr(), (float*)OO.data_ptr(), (float)scale, (float)i3, (float)i4, (int)nst, (int)nkv, (int)nb)
    if (rnd) L_(true); else L_(false);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pkv_split launch");
}
'''
CPP='void pkv_split_launch('+_A+');'
_mod=None;SHIM=[None]      # SHIM: cpu163.py's host build of the same BODY
def mod():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline;os.environ.setdefault('TORCH_CUDA_ARCH_LIST','8.9;12.0');src=HEAD+BODY+LAUNCH;h=hashlib.md5((src+os.environ['TORCH_CUDA_ARCH_LIST']).encode()).hexdigest()[:10];d=os.environ.get('E163_EXTDIR','/tmp/attn163_ext')+'_'+h;os.makedirs(d,exist_ok=True)
        import fcntl
        with open(d+'/lock163','w') as f:      # several jobs of one node start at once
            fcntl.flock(f,fcntl.LOCK_EX);_mod=load_inline('attn163_'+h,cpp_sources=CPP,cuda_sources=src,functions=['pkv_split_launch'],extra_cuda_cflags=['-O3'],build_directory=d,verbose=False)
    return _mod
def split(st,a,N,qf,qw,done,MO,LO,OO,sc,nst,nsp):
    """partials of rows 0 .. N - 1 in layer a (its place in the store) into slots 0 .. nsp - 1; a part past a row's end is not written"""
    import engine98f as EF;rnd=int(os.environ.get('PKV163_ROUND','1')=='1');f=SHIM[0] or mod().pkv_split_launch
    f(qf,qw,st.C['K'][a],st.C['V'][a],st.S['K'][a],st.S['V'][a],st.X[a],st.tab,st.sg['K'][a],st.sg['V'][a],done,MO,LO,OO,float(sc),float(EF._INV[3]),float(EF._INV[4]),nst,4,st.NB,nsp,rnd)
def attend(g,qr,Ly,done,lens,sc,nsp_in):
    """qr [rows, 16, 256] fp32 rotated queries -> [rows, 16, 256] fp32, rotated basis"""
    import torch;J,EF,EJ,KN=g['J'],g['EF'],g['EJ'],g['KN'];N,Hh,D=qr.shape;dev=qr.device;assert (Hh,D,Ly.nkv,EJ.KVG,Ly.wk.shape[2])==(16,256,4,128,256);J.arg[Ly.li]=(sc,nsp_in);st=J.ov;qf=qr.contiguous();qw=(qf@EF.HP.hadamard(D,dev).float()).contiguous()
    nsp=(st.NB*128+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;new=lambda *s:torch.empty(N*4*nst*16,*s,device=dev,dtype=torch.float32);MO,LO,OO=new(),new(),new(D);a2=torch.minimum(J.a2[:N],done)
    split(st,st.li[Ly.li],N,qf,qw,a2,MO,LO,OO,sc,nst,nsp);KN['ring'](qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,Hh,D,device=dev,dtype=torch.float32);KN['merge'](MO,LO,OO,a2,out,nsp,nst,nrp,SPL);return out
