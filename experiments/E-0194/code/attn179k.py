"""attn179k.py (step 179): attn164.py's kernel (CUDA C++, one CTA = one head of one row x 2,048 tokens, 4 warps, a warp takes one block of 128 after the other) over pkv179k's store. Changed: 2 bit is read as 3 and 4 bit are (codes, BF16 max / min a group), so no turned query, no turned output, no token or channel scale; the last block's V comes from the V ring; a PM-KVQ row's first token comes from F.
The two block functions are attn164.py's text, changed at three places (HELP). Values are rounded to BF16 as torch holds them. Window and merge = the engine's Triton kernels, as before"""
import os,hashlib,attn164 as A4
SPL=2048;HEAD=A4.HEAD
def _help():
    s=A4.BODY;a,b=s.index('// 1 / -1 by bit c'),s.index('template <int W> __device__ __forceinline__ unsigned code');s=s[:a]+s[b:];s=s[:s.index('// Hadamard transform')]
    for x,y,n in(('            if (W == 2) { s[j] = hf2f(*(const half16*)(S + d)); m[j] = hf2f(*(const half16*)(S + 256 + d)); }\n            else { const float x','            { const float x',1),('            if (W == 2) { s[j] = hf2f(*(const half16*)(S + t)); m[j] = hf2f(*(const half16*)(S + 128 + t)); }\n            else { const int k','            { const int k',1),('RND && W != 2','RND',2)): assert s.count(x)==n,(s.count(x),x);s=s.replace(x,y)
    return s
BODY=_help()+r'''
// Q [rows * NKV, R, D]; CD, SD pools; TAB [rows, NKV, NB, 12]; WT [rows, NKV, 2]; FT [rows, 2, NKV, D] exact first tokens of rows with PM; WV [rows, NKV, 256, D] V ring
__global__ void __launch_bounds__(NWP * 32) pkc_split(const float* __restrict__ QP, const int* __restrict__ CD, const short* __restrict__ SD, const int* __restrict__ TAB, const int* __restrict__ WT, const short* __restrict__ FT, const int* __restrict__ PM, const short* __restrict__ WV,
        const int64_t* __restrict__ DONE, float* __restrict__ MO, float* __restrict__ LO, float* __restrict__ OO, float scale, float i2, float i3, float i4, int NST, int NKV, int NB) {
    __shared__ float4 q4[D];
    __shared__ float4 pw[NWP][128];          // weights of the block
    __shared__ float ow[NWP][R * D];
    __shared__ float mw[NWP][R], lw[NWP][R];
    const int pid = blockIdx.x, sp = blockIdx.y, r = pid / NKV, h = pid % NKV, wk = WT[2 * pid], wv = WT[2 * pid + 1], nb = (int)(DONE[r] >> 7);
    if (sp * NBC >= nb) return;
    const float ik = wk == 2 ? i2 : wk == 3 ? i3 : i4, iv = wv == 2 ? i2 : wv == 3 ? i3 : i4;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    for (int d = tid; d < D; d += NWP * 32) { const float* a = QP + (long)pid * R * D + d; q4[d] = make_float4(a[0], a[D], a[2 * D], a[3 * D]); }
    __syncthreads();
    float mm[R], ll[R]; bool any = false;
    #pragma unroll
    for (int q = 0; q < R; q++) { mm[q] = -INFINITY; ll[q] = 0.f; }
    for (int bi = wp; bi < NBC; bi += NWP) {
        const int b = sp * NBC + bi; if (b >= nb) break;
        const bool first = b == 0 && PM[r]; int e[ENT];
        #pragma unroll
        for (int k = 0; k < ENT; k++) e[k] = TAB[((long)pid * NB + b) * ENT + k];
        float mb[R], lb[R];
        {   // ---- K
            float acc[R][16], bias[R]; const int tg = lane >> 2, part = lane & 3;
            if (wk == 2) kblk<2, true>(CD, SD, e, tg, part, ik, q4, acc, bias); else if (wk == 3) kblk<3, true>(CD, SD, e, tg, part, ik, q4, acc, bias); else kblk<4, true>(CD, SD, e, tg, part, ik, q4, acc, bias);
            if (first && tg == 0) {      // token 0 of the block is the exact one
                const short* F = FT + ((long)r * 2 * NKV + h) * D;
                #pragma unroll
                for (int q = 0; q < R; q++) acc[q][0] = 0.f;
                for (int d = part * 64; d < part * 64 + 64; d++) { const float x = bf2f(*(const bf16*)(F + d)); const float4 q = q4[d]; acc[0][0] = fmaf(q.x, x, acc[0][0]); acc[1][0] = fmaf(q.y, x, acc[1][0]); acc[2][0] = fmaf(q.z, x, acc[2][0]); acc[3][0] = fmaf(q.w, x, acc[3][0]); }
            }
            __syncwarp();
            #pragma unroll
            for (int q = 0; q < R; q++) {
                #pragma unroll
                for (int k = 1; k < 4; k <<= 1)
                    #pragma unroll
                    for (int i = 0; i < 16; i++) acc[q][i] += __shfl_xor_sync(0xffffffffu, acc[q][i], k);
                mb[q] = -INFINITY; lb[q] = 0.f;
                #pragma unroll
                for (int i = 0; i < 16; i++) { acc[q][i] *= scale; mb[q] = fmaxf(mb[q], acc[q][i]); }
                #pragma unroll
                for (int k = 4; k < 32; k <<= 1) mb[q] = fmaxf(mb[q], __shfl_xor_sync(0xffffffffu, mb[q], k));
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                const int i = part * 4 + j; float x[R];
                #pragma unroll
                for (int q = 0; q < R; q++) { x[q] = 0.f;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) if (k == i) x[q] = acc[q][k];
                    x[q] = expf(x[q] - mb[q]); lb[q] += x[q]; }
                pw[wp][tg * 16 + i] = make_float4(x[0], x[1], x[2], x[3]);
            }
            #pragma unroll
            for (int q = 0; q < R; q++)
                #pragma unroll
                for (int k = 1; k < 32; k <<= 1) lb[q] += __shfl_xor_sync(0xffffffffu, lb[q], k);
        }
        __syncwarp();
        float o[R][16], bs[R]; const int ts = lane >> 4, u = lane & 15; float4 p0 = make_float4(0.f, 0.f, 0.f, 0.f);
        const short* E = 0;      // tokens read as BF16: the V ring (whole block) or the first token
        if (b == nb - 1) {
            E = WV + ((long)pid * 256 + ((b & 1) << 7)) * D + 16 * u;
            #pragma unroll
            for (int q = 0; q < R; q++)
                #pragma unroll
                for (int i = 0; i < 16; i++) o[q][i] = 0.f;
            for (int t = ts; t < 128; t += 2) { const float4 p = pw[wp][t];
                #pragma unroll
                for (int i = 0; i < 16; i++) { const float x = bf2f(*(const bf16*)(E + (long)t * D + i)); o[0][i] = fmaf(p.x, x, o[0][i]); o[1][i] = fmaf(p.y, x, o[1][i]); o[2][i] = fmaf(p.z, x, o[2][i]); o[3][i] = fmaf(p.w, x, o[3][i]); } }
        } else {
            if (first) { p0 = pw[wp][0]; __syncwarp(); if (lane == 0) pw[wp][0] = make_float4(0.f, 0.f, 0.f, 0.f); __syncwarp(); }
            if (wv == 2) vblk<2, true>(CD, SD, e + 6, ts, u, iv, pw[wp], o, bs); else if (wv == 3) vblk<3, true>(CD, SD, e + 6, ts, u, iv, pw[wp], o, bs); else vblk<4, true>(CD, SD, e + 6, ts, u, iv, pw[wp], o, bs);
            if (first && ts == 0) { E = FT + (((long)r * 2 + 1) * NKV + h) * D + 16 * u;
                #pragma unroll
                for (int i = 0; i < 16; i++) { const float x = bf2f(*(const bf16*)(E + i)); o[0][i] = fmaf(p0.x, x, o[0][i]); o[1][i] = fmaf(p0.y, x, o[1][i]); o[2][i] = fmaf(p0.z, x, o[2][i]); o[3][i] = fmaf(p0.w, x, o[3][i]); } }
        }
        __syncwarp();
        #pragma unroll
        for (int q = 0; q < R; q++) {
            #pragma unroll
            for (int i = 0; i < 16; i++) o[q][i] += __shfl_xor_sync(0xffffffffu, o[q][i], 16);
            const float M = fmaxf(mm[q], mb[q]), fo = any ? expf(mm[q] - M) : 0.f, fn = expf(mb[q] - M); mm[q] = M; ll[q] = ll[q] * fo + lb[q] * fn;
            if (lane < 16)
                #pragma unroll
                for (int i = 0; i < 16; i++) { float* x = &ow[wp][q * D + 16 * u + i]; *x = (any ? *x * fo : 0.f) + o[q][i] * fn; }
        }
        any = true; __syncwarp();
    }
'''+A4.BODY[A4.BODY.index('    if (lane == 0)\n        #pragma unroll\n        for (int q = 0; q < R; q++) { mw[wp][q]'):]
_T=('q','cd','sd','tab','wt','ft','pm','wv','done','MO','LO','OO');_C=('float','int','short','int','int','short','int','short','int64_t')+('float',)*3;NC=9
_A=', '.join('torch::Tensor '+x for x in _T)+', double scale, double i2, double i3, double i4, int64_t nst, int64_t nkv, int64_t nb, int64_t nsp'
LAUNCH='void pkc_split_launch('+_A+r''') {
    dim3 grid(q.size(0) * nkv, nsp); auto st = at::cuda::getCurrentCUDAStream();
    pkc_split<<<grid, NWP * 32, 0, st>>>(PTRS, (float)scale, (float)i2, (float)i3, (float)i4, (int)nst, (int)nkv, (int)nb);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "pkc_split launch");
}
'''.replace('PTRS',', '.join(f'({c}*){x}.data_ptr()' for c,x in zip(_C,_T)))
CPP='void pkc_split_launch('+_A+');';_mod=None;SHIM=[None]      # SHIM: test179k.py's host build of the same BODY
def mod():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline;os.environ.setdefault('TORCH_CUDA_ARCH_LIST','8.9;12.0');src=HEAD+BODY+LAUNCH;h=hashlib.md5((src+os.environ['TORCH_CUDA_ARCH_LIST']).encode()).hexdigest()[:10];d=os.environ.get('E179_EXTDIR','/tmp/attn179k_ext')+'_'+h;os.makedirs(d,exist_ok=True)
        import fcntl
        with open(d+'/lock179k','w') as f: fcntl.flock(f,fcntl.LOCK_EX);_mod=load_inline('attn179k_'+h,cpp_sources=CPP,cuda_sources=src,functions=['pkc_split_launch'],extra_cuda_cflags=['-O3'],build_directory=d,verbose=False)
    return _mod
def split(st,a,wv,qf,done,MO,LO,OO,sc,nst,nsp):
    """partials of the stored blocks of layer a (its place in the store) into slots 0 .. nsp - 1; a part past a row's end is not written"""
    import engine98f as EF;(SHIM[0] or mod().pkc_split_launch)(qf,st.C,st.S,st.tab[a],st.wt[a],st.F[a],st.pm,wv,done,MO,LO,OO,float(sc),*(float(EF._INV[w]) for w in(2,3,4)),nst,4,st.NB,nsp)
def attend(g,qr,Ly,done,lens,sc,nsp_in):
    """qr [rows, 16, 256] fp32 rotated queries -> the same shape, rotated basis"""
    import torch;J,EF,EJ,KN=g['J'],g['EF'],g['EJ'],g['KN'];N,Hh,D=qr.shape;dev=qr.device;assert (Hh,D,Ly.nkv,EJ.KVG,Ly.wk.shape[2],Ly.wv.shape[2])==(16,256,4,128,256,256);J.arg[Ly.li]=(sc,nsp_in);st=J.ov;qf=qr.contiguous()
    nsp=(st.NB*128+SPL-1)//SPL;nrp=EF.W//EJ.RING_PART;nst=nsp+nrp;new=lambda *s:torch.empty(N*4*nst*16,*s,device=dev,dtype=torch.float32);MO,LO,OO=new(),new(),new(D);a2=torch.minimum(J.a2[:N],done)
    split(st,st.li[Ly.li],Ly.wv,qf,a2,MO,LO,OO,sc,nst,nsp);KN['ring'](qf,Ly,done,lens,MO,LO,OO,sc,nsp,nst,nrp);out=torch.empty(N,Hh,D,device=dev,dtype=torch.float32);KN['merge'](MO,LO,OO,a2,out,nsp,nst,nrp,SPL);return out
