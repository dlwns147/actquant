// E-0080: copy of search_tf5 packed_attn.cu; stored side info is (max, min) BF16 per group instead of (scale, min), and
// v = bf16(code * ((max - min) / qmax) + min) in fp32 = E-0068's fake-quant arithmetic (common59.fq_asym).
// E-0048 (D-031): packed KIVI decode kernels, numerically matched to the fake-quant path.
//
// Differences to gemv_cuda.cu (bgemv{2,4,8}_kernel_outer_dim):
//  * q.K logits are written in fp32 with the softmax scale applied inside the kernel (the old path stored the UNSCALED
//    q.K in the activation dtype: bf16 keeps 8 mantissa bits, so a raw logit of ~2000 was rounded to a multiple of 8
//    before the 1/sqrt(d) scale; fp16 overflows above 65504);
//  * the probabilities enter the V product in fp32 (the old path rounded them to bf16 / fp16 first);
//  * both kernels read the cache in its NATIVE layout (K: [BH_kv, D, T/pf] codes + [BH_kv, D, T/G] scale / min; V: [BH_kv,
//    T, D/pf] codes + [BH_kv, T, D/G]) -- the old wrapper made a transposed contiguous copy of the whole packed cache and
//    its scales at every decode step and layer;
//  * GQA: one kv head is read once for all R = nh / nh_kv query heads (old: read R times);
//  * the V product is split over tokens (split-K) so long contexts fill the GPU; partial sums are reduced in fp32 by the
//    caller in a fixed order (deterministic).
// Dequantisation reproduces fake_quant's arithmetic exactly: v = rnd(rnd(code * scale) + mn), rnd = round to the cache
// dtype (fake_quant evaluates `data * scale + mn` as two dtype ops), so the K / V values entering the products are the
// bit-identical values the fake-quant cache holds; products and sums are fp32.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ float tf(const half x) { return __half2float(x); }
__device__ __forceinline__ float tf(const __nv_bfloat16 x) { return __bfloat162float(x); }
// round an fp32 value to the cache dtype and back (fake_quant computes `data * scale + mn` in that dtype: two roundings)
__device__ __forceinline__ float rt(const float x, const half) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float rt(const float x, const __nv_bfloat16) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ---------------------------------------------------------------------------------------------------------------------
// logits[bh, t] = scale * sum_d q[bh, d] * (code[kv, d, t] * ks[kv, d, t / G] + km[kv, d, t / G])
// grid (ceil(Tp / 128), BH_kv), block 128; thread = one packed word (PF tokens) of one kv head, all R query heads.
template <typename T, int BITS, int R>
__global__ void qk_packed_kernel(const float* __restrict__ q, const int32_t* __restrict__ kq, const T* __restrict__ ks,
                                 const T* __restrict__ km, float* __restrict__ out, const int D, const int Tp,
                                 const int G, const int group_size, const float scale) {
  constexpr int PF = 32 / BITS;
  constexpr unsigned MASK = (1u << BITS) - 1u;
  extern __shared__ float sq[];  // [R][D]
  const int kv = blockIdx.y;
  for (int i = threadIdx.x; i < R * D; i += blockDim.x) sq[i] = q[(size_t)kv * R * D + i];
  __syncthreads();
  const int tp = blockIdx.x * blockDim.x + threadIdx.x;
  if (tp >= Tp) return;
  const int g = (tp * PF) / group_size;  // group_size % PF == 0: the PF tokens of a word share one group
  const int32_t* kp = kq + (size_t)kv * D * Tp + tp;
  const T* sp = ks + (size_t)kv * D * G + g;
  const T* mp = km + (size_t)kv * D * G + g;
  float acc[R][PF];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < PF; i++) acc[r][i] = 0.f;
  for (int d = 0; d < D; d++) {
    const uint32_t w = (uint32_t)kp[(size_t)d * Tp];
    const float m = tf(mp[(size_t)d * G]);
    const float s = fmaxf(__fmul_rn(__fsub_rn(tf(sp[(size_t)d * G]), m), 1.0f / (float)MASK), 1e-10f);
    float v[PF];
#pragma unroll
    for (int i = 0; i < PF; i++) v[i] = rt(__fadd_rn(__fmul_rn((float)((w >> (i * BITS)) & MASK), s), m), T{});
#pragma unroll
    for (int r = 0; r < R; r++) {
      const float qd = sq[r * D + d];
#pragma unroll
      for (int i = 0; i < PF; i++) acc[r][i] = fmaf(qd, v[i], acc[r][i]);
    }
  }
  const int Tt = Tp * PF;
#pragma unroll
  for (int r = 0; r < R; r++) {
    float* o = out + ((size_t)kv * R + r) * Tt + (size_t)tp * PF;
#pragma unroll
    for (int i = 0; i < PF; i++) o[i] = scale * acc[r][i];
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// part[split, bh, d] = sum_{t in chunk(split)} p[bh, t] * (code[kv, t, d] * vs[kv, t, d / G] + vm[kv, t, d / G])
// grid (nsplit, BH_kv), block 256: thread = (word j = tid % Dp, token lane l = tid / Dp).
template <typename T, int BITS, int R>
__global__ void pv_packed_kernel(const float* __restrict__ p, const int64_t ldp, const int32_t* __restrict__ vq,
                                 const T* __restrict__ vs, const T* __restrict__ vm, float* __restrict__ part,
                                 const int D, const int Tv, const int Gd, const int group_size, const int chunk,
                                 const int BH) {
  constexpr int PF = 32 / BITS;
  constexpr unsigned MASK = (1u << BITS) - 1u;
  extern __shared__ float red[];  // [TL][D]
  const int kv = blockIdx.y;
  const int split = blockIdx.x;
  const int Dp = D / PF;
  const int TL = blockDim.x / Dp;
  const int j = threadIdx.x % Dp;
  const int l = threadIdx.x / Dp;
  const bool active = l < TL;
  const int t0 = split * chunk;
  const int t1 = min(Tv, t0 + chunk);
  const int gidx = (j * PF) / group_size;  // group_size % PF == 0
  float acc[R][PF];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < PF; i++) acc[r][i] = 0.f;
  if (active) {
    const int32_t* vp = vq + (size_t)kv * Tv * Dp + j;
    const T* sp = vs + (size_t)kv * Tv * Gd + gidx;
    const T* mp = vm + (size_t)kv * Tv * Gd + gidx;
    const float* pp = p + (size_t)kv * R * ldp;
    for (int t = t0 + l; t < t1; t += TL) {
      const uint32_t w = (uint32_t)vp[(size_t)t * Dp];
      const float m = tf(mp[(size_t)t * Gd]);
      const float s = fmaxf(__fmul_rn(__fsub_rn(tf(sp[(size_t)t * Gd]), m), 1.0f / (float)MASK), 1e-10f);
      float v[PF];
#pragma unroll
      for (int i = 0; i < PF; i++) v[i] = rt(__fadd_rn(__fmul_rn((float)((w >> (i * BITS)) & MASK), s), m), T{});
#pragma unroll
      for (int r = 0; r < R; r++) {
        const float pr = pp[(size_t)r * ldp + t];
#pragma unroll
        for (int i = 0; i < PF; i++) acc[r][i] = fmaf(pr, v[i], acc[r][i]);
      }
    }
  }
  // reduce over the TL token lanes, one query head at a time (fixed order: deterministic)
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (active) {
#pragma unroll
      for (int i = 0; i < PF; i++) red[l * D + j * PF + i] = acc[r][i];
    }
    __syncthreads();
    for (int dd = threadIdx.x; dd < D; dd += blockDim.x) {
      float sum = 0.f;
      for (int ll = 0; ll < TL; ll++) sum += red[ll * D + dd];
      part[((size_t)split * BH + (size_t)kv * R + r) * D + dd] = sum;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------------------------------------------------
#define DISPATCH_R(R_, ...)                                                   \
  switch (R_) {                                                               \
    case 1: { constexpr int RR = 1; __VA_ARGS__; } break;                     \
    case 2: { constexpr int RR = 2; __VA_ARGS__; } break;                     \
    case 3: { constexpr int RR = 3; __VA_ARGS__; } break;                     \
    case 4: { constexpr int RR = 4; __VA_ARGS__; } break;                     \
    case 5: { constexpr int RR = 5; __VA_ARGS__; } break;                     \
    case 6: { constexpr int RR = 6; __VA_ARGS__; } break;                     \
    case 7: { constexpr int RR = 7; __VA_ARGS__; } break;                     \
    case 8: { constexpr int RR = 8; __VA_ARGS__; } break;                     \
    default: TORCH_CHECK(false, "packed_attn: GQA ratio ", R_, " not in 1..8"); \
  }

#define DISPATCH_BITS(B_, ...)                                                \
  switch (B_) {                                                               \
    case 2: { constexpr int BB = 2; __VA_ARGS__; } break;                     \
    case 4: { constexpr int BB = 4; __VA_ARGS__; } break;                     \
    case 8: { constexpr int BB = 8; __VA_ARGS__; } break;                     \
    default: TORCH_CHECK(false, "packed_attn: bits ", B_, " not in {2,4,8}"); \
  }

// q: [BH_kv * R, D] fp32 contiguous; kq: [BH_kv, D, Tp] int32; ks / km: [BH_kv, D, G] (half / bf16) -> [BH_kv*R, Tp*PF] fp32
torch::Tensor qk_packed(torch::Tensor q, torch::Tensor kq, torch::Tensor ks, torch::Tensor km, int64_t bits,
                        int64_t group_size, double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat && q.is_contiguous(), "q: contiguous fp32 cuda");
  TORCH_CHECK(kq.scalar_type() == at::kInt && kq.is_contiguous() && kq.dim() == 3, "kq: contiguous int32 [BHkv, D, Tp]");
  TORCH_CHECK(ks.is_contiguous() && km.is_contiguous() && ks.scalar_type() == km.scalar_type(), "ks / km");
  const int BHkv = kq.size(0), D = kq.size(1), Tp = kq.size(2), G = ks.size(2);
  const int pf = 32 / bits;
  TORCH_CHECK(group_size % pf == 0 && (int64_t)Tp * pf == (int64_t)G * group_size, "group / length mismatch");
  TORCH_CHECK(q.size(1) == D && q.size(0) % BHkv == 0, "q shape");
  const int R = q.size(0) / BHkv;
  auto out = torch::empty({q.size(0), (int64_t)Tp * pf}, q.options());
  if (Tp == 0) return out;
  const dim3 grid((Tp + 127) / 128, BHkv), block(128);
  const size_t smem = sizeof(float) * R * D;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_BITS(bits, DISPATCH_R(R, {
    if (ks.scalar_type() == at::kHalf)
      qk_packed_kernel<half, BB, RR><<<grid, block, smem, stream>>>(q.data_ptr<float>(), kq.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(ks.data_ptr<at::Half>()), reinterpret_cast<const half*>(km.data_ptr<at::Half>()),
          out.data_ptr<float>(), D, Tp, G, group_size, (float)scale);
    else if (ks.scalar_type() == at::kBFloat16)
      qk_packed_kernel<__nv_bfloat16, BB, RR><<<grid, block, smem, stream>>>(q.data_ptr<float>(), kq.data_ptr<int32_t>(),
          reinterpret_cast<const __nv_bfloat16*>(ks.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(km.data_ptr<at::BFloat16>()), out.data_ptr<float>(), D, Tp, G,
          group_size, (float)scale);
    else TORCH_CHECK(false, "scales must be fp16 / bf16");
  }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// p: [BH, >=Tv] fp32 with row stride ldp (a slice is fine); vq: [BH_kv, Tv, Dp]; vs / vm: [BH_kv, Tv, Gd]
// -> partial sums [nsplit, BH, D] fp32 (caller sums over dim 0)
torch::Tensor pv_packed(torch::Tensor p, torch::Tensor vq, torch::Tensor vs, torch::Tensor vm, int64_t bits,
                        int64_t group_size, int64_t nsplit) {
  TORCH_CHECK(p.is_cuda() && p.scalar_type() == at::kFloat && p.dim() == 2 && p.stride(1) == 1, "p: fp32 [BH, T] rows");
  TORCH_CHECK(vq.scalar_type() == at::kInt && vq.is_contiguous() && vq.dim() == 3, "vq: contiguous int32 [BHkv, T, Dp]");
  TORCH_CHECK(vs.is_contiguous() && vm.is_contiguous() && vs.scalar_type() == vm.scalar_type(), "vs / vm");
  const int BHkv = vq.size(0), Tv = vq.size(1), Dp = vq.size(2), Gd = vs.size(2);
  const int pf = 32 / bits;
  const int D = Dp * pf;
  TORCH_CHECK(group_size % pf == 0 && Gd * group_size == D, "V group mismatch");
  TORCH_CHECK(p.size(0) % BHkv == 0 && p.size(1) >= Tv, "p shape");
  const int BH = p.size(0);
  const int R = BH / BHkv;
  const int threads = 256;
  TORCH_CHECK(Dp <= threads, "head dim too large");
  if (nsplit < 1) nsplit = 1;
  const int chunk = (Tv + nsplit - 1) / nsplit;
  nsplit = (Tv + chunk - 1) / chunk;
  if (nsplit < 1) nsplit = 1;
  auto part = torch::empty({nsplit, (int64_t)BH, (int64_t)D}, p.options());
  const int TL = threads / Dp;
  const size_t smem = sizeof(float) * TL * D;
  const dim3 grid(nsplit, BHkv), block(threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_BITS(bits, DISPATCH_R(R, {
    if (vs.scalar_type() == at::kHalf)
      pv_packed_kernel<half, BB, RR><<<grid, block, smem, stream>>>(p.data_ptr<float>(), p.stride(0),
          vq.data_ptr<int32_t>(), reinterpret_cast<const half*>(vs.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(vm.data_ptr<at::Half>()), part.data_ptr<float>(), D, Tv, Gd, group_size, chunk, BH);
    else if (vs.scalar_type() == at::kBFloat16)
      pv_packed_kernel<__nv_bfloat16, BB, RR><<<grid, block, smem, stream>>>(p.data_ptr<float>(), p.stride(0),
          vq.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(vs.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(vm.data_ptr<at::BFloat16>()), part.data_ptr<float>(), D, Tv, Gd,
          group_size, chunk, BH);
    else TORCH_CHECK(false, "scales must be fp16 / bf16");
  }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return part;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk_packed", &qk_packed, "packed K: fp32 scaled logits (E-0048)");
  m.def("pv_packed", &pv_packed, "packed V: split-K fp32 partial outputs (E-0048)");
}
