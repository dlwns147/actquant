// E-0051 (D-038): packed 3-bit KIVI decode kernels, HQQ bitpacking (hqq/core/bitpack.py pack_3bit_32: 10 3-bit codes
// per int32, 2 spare bits), numerically matched to fake_quant like E-0048's csrc/packed_attn.cu (unchanged).
//
// Packing (both K and V): along the head dim D. With W = ceil(D / 10) words per token (D = 128: W = 13, 2 pad codes),
// channel d = k * W + r lives in word r at bit shift 27 - 3 k (pack_3bit_32 applied to the [D, ...] tensor: row block k
// of size W goes to shift 27 - 3 k). The quantisation groups are those of KIVI and are NOT changed by the packing:
//   K (per-channel): codes [BH_kv, T, W]; scale / min [BH_kv, D, T / gk] (groups of gk tokens per channel)
//   V (per-token)  : codes [BH_kv, T, W]; scale / min [BH_kv, T, D / gv] (groups of gv channels per token)
// Packing along D lets the K cache grow by any number of tokens (flushes append rows) at 3.25 bits / code (D = 128).
// Dequantisation: v = rnd(rnd(code * scale) + mn) in the cache dtype (fake_quant's two dtype ops), products / sums fp32.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ float tf(const half x) { return __half2float(x); }
__device__ __forceinline__ float tf(const __nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rt(const float x, const half) { return __half2float(__float2half_rn(x)); }
__device__ __forceinline__ float rt(const float x, const __nv_bfloat16) { return __bfloat162float(__float2bfloat16_rn(x)); }

constexpr int WMAX = 16;  // D <= 160

// logits[kv*R + r, t] = scale * sum_d q[kv*R + r, d] * deq(code(t, d)), d in natural order 0..D-1
// grid (ceil(T / 128), BH_kv), block 128: thread = one token of one kv head, all R query heads.
template <typename T, int R>
__global__ void qk3_kernel(const float* __restrict__ q, const int32_t* __restrict__ kq, const T* __restrict__ ks,
                           const T* __restrict__ km, float* __restrict__ out, const int D, const int W, const int Tt,
                           const int G, const int group_size, const float scale) {
  extern __shared__ float sq[];  // [R][D]
  const int kv = blockIdx.y;
  for (int i = threadIdx.x; i < R * D; i += blockDim.x) sq[i] = q[(size_t)kv * R * D + i];
  __syncthreads();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= Tt) return;
  uint32_t w[WMAX];
  const int32_t* kp = kq + ((size_t)kv * Tt + t) * W;
  for (int j = 0; j < W; j++) w[j] = (uint32_t)kp[j];
  const int g = t / group_size;
  const T* sp = ks + (size_t)kv * D * G + g;
  const T* mp = km + (size_t)kv * D * G + g;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
  for (int d = 0; d < D; d++) {
    const int kk = d / W, j = d - kk * W;
    const uint32_t c = (w[j] >> (27 - 3 * kk)) & 7u;
    const float v = rt(rt((float)c * tf(sp[(size_t)d * G]), T{}) + tf(mp[(size_t)d * G]), T{});
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = fmaf(sq[r * D + d], v, acc[r]);
  }
#pragma unroll
  for (int r = 0; r < R; r++) out[((size_t)kv * R + r) * Tt + t] = scale * acc[r];
}

// part[split, kv*R + r, d] = sum_{t in chunk(split)} p[kv*R + r, t] * deq(code(t, d))
// grid (nsplit, BH_kv), block 256: thread = (word j = tid % W, token lane l = tid / W); a word holds channels k*W + j.
template <typename T, int R>
__global__ void pv3_kernel(const float* __restrict__ p, const int64_t ldp, const int32_t* __restrict__ vq,
                           const T* __restrict__ vs, const T* __restrict__ vm, float* __restrict__ part, const int D,
                           const int W, const int Tv, const int Gd, const int group_size, const int chunk, const int BH) {
  extern __shared__ float red[];  // [TL][D]
  const int kv = blockIdx.y;
  const int split = blockIdx.x;
  const int TL = blockDim.x / W;
  const int j = threadIdx.x % W;
  const int l = threadIdx.x / W;
  const bool active = l < TL;
  const int t0 = split * chunk;
  const int t1 = min(Tv, t0 + chunk);
  float acc[R][10];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < 10; i++) acc[r][i] = 0.f;
  if (active) {
    const int32_t* vp = vq + (size_t)kv * Tv * W + j;
    const T* sp = vs + (size_t)kv * Tv * Gd;
    const T* mp = vm + (size_t)kv * Tv * Gd;
    const float* pp = p + (size_t)kv * R * ldp;
    for (int t = t0 + l; t < t1; t += TL) {
      const uint32_t w = (uint32_t)vp[(size_t)t * W];
      float v[10];
#pragma unroll
      for (int kk = 0; kk < 10; kk++) {
        const int d = kk * W + j;
        if (d < D) {
          const int g = d / group_size;
          v[kk] = rt(rt((float)((w >> (27 - 3 * kk)) & 7u) * tf(sp[(size_t)t * Gd + g]), T{}) +
                     tf(mp[(size_t)t * Gd + g]), T{});
        } else {
          v[kk] = 0.f;
        }
      }
#pragma unroll
      for (int r = 0; r < R; r++) {
        const float pr = pp[(size_t)r * ldp + t];
#pragma unroll
        for (int kk = 0; kk < 10; kk++) acc[r][kk] = fmaf(pr, v[kk], acc[r][kk]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (active) {
#pragma unroll
      for (int kk = 0; kk < 10; kk++) {
        const int d = kk * W + j;
        if (d < D) red[l * D + d] = acc[r][kk];
      }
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

#define DISPATCH_R(R_, ...)                                                    \
  switch (R_) {                                                                \
    case 1: { constexpr int RR = 1; __VA_ARGS__; } break;                      \
    case 2: { constexpr int RR = 2; __VA_ARGS__; } break;                      \
    case 4: { constexpr int RR = 4; __VA_ARGS__; } break;                      \
    case 8: { constexpr int RR = 8; __VA_ARGS__; } break;                      \
    default: TORCH_CHECK(false, "packed3: GQA ratio ", R_, " not in 1,2,4,8"); \
  }

// q [BH_kv*R, D] fp32; kq [BH_kv, T, W] int32; ks / km [BH_kv, D, G] -> [BH_kv*R, T] fp32
torch::Tensor qk3(torch::Tensor q, torch::Tensor kq, torch::Tensor ks, torch::Tensor km, int64_t group_size, double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kFloat && q.is_contiguous(), "q: contiguous fp32 cuda");
  TORCH_CHECK(kq.scalar_type() == at::kInt && kq.is_contiguous() && kq.dim() == 3, "kq: contiguous int32 [BHkv, T, W]");
  TORCH_CHECK(ks.is_contiguous() && km.is_contiguous() && ks.scalar_type() == km.scalar_type() && ks.dim() == 3, "ks / km");
  const int BHkv = kq.size(0), Tt = kq.size(1), W = kq.size(2), D = ks.size(1), G = ks.size(2);
  TORCH_CHECK(W == (D + 9) / 10 && W <= WMAX, "W != ceil(D / 10)");
  TORCH_CHECK((int64_t)G * group_size == Tt, "K group / length mismatch");
  TORCH_CHECK(q.size(1) == D && q.size(0) % BHkv == 0, "q shape");
  const int R = q.size(0) / BHkv;
  auto out = torch::empty({q.size(0), (int64_t)Tt}, q.options());
  if (Tt == 0) return out;
  const dim3 grid((Tt + 127) / 128, BHkv), block(128);
  const size_t smem = sizeof(float) * R * D;
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_R(R, {
    if (ks.scalar_type() == at::kHalf)
      qk3_kernel<half, RR><<<grid, block, smem, stream>>>(q.data_ptr<float>(), kq.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(ks.data_ptr<at::Half>()), reinterpret_cast<const half*>(km.data_ptr<at::Half>()),
          out.data_ptr<float>(), D, W, Tt, G, group_size, (float)scale);
    else if (ks.scalar_type() == at::kBFloat16)
      qk3_kernel<__nv_bfloat16, RR><<<grid, block, smem, stream>>>(q.data_ptr<float>(), kq.data_ptr<int32_t>(),
          reinterpret_cast<const __nv_bfloat16*>(ks.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(km.data_ptr<at::BFloat16>()), out.data_ptr<float>(), D, W, Tt, G,
          group_size, (float)scale);
    else TORCH_CHECK(false, "scales must be fp16 / bf16");
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// p [BH, >=Tv] fp32 rows (stride ldp); vq [BH_kv, Tv, W]; vs / vm [BH_kv, Tv, D / gv] -> partial sums [nsplit, BH, D]
torch::Tensor pv3(torch::Tensor p, torch::Tensor vq, torch::Tensor vs, torch::Tensor vm, int64_t group_size, int64_t nsplit) {
  TORCH_CHECK(p.is_cuda() && p.scalar_type() == at::kFloat && p.dim() == 2 && p.stride(1) == 1, "p: fp32 [BH, T] rows");
  TORCH_CHECK(vq.scalar_type() == at::kInt && vq.is_contiguous() && vq.dim() == 3, "vq: contiguous int32 [BHkv, T, W]");
  TORCH_CHECK(vs.is_contiguous() && vm.is_contiguous() && vs.scalar_type() == vm.scalar_type(), "vs / vm");
  const int BHkv = vq.size(0), Tv = vq.size(1), W = vq.size(2), Gd = vs.size(2);
  const int D = Gd * group_size;
  TORCH_CHECK(W == (D + 9) / 10 && W <= WMAX, "W != ceil(D / 10)");
  TORCH_CHECK(p.size(0) % BHkv == 0 && p.size(1) >= Tv, "p shape");
  const int BH = p.size(0);
  const int R = BH / BHkv;
  const int threads = 256;
  if (nsplit < 1) nsplit = 1;
  int chunk = (Tv + nsplit - 1) / nsplit;
  if (chunk < 1) chunk = 1;
  nsplit = (Tv + chunk - 1) / chunk;
  if (nsplit < 1) nsplit = 1;
  auto part = torch::zeros({nsplit, (int64_t)BH, (int64_t)D}, p.options());
  if (Tv == 0) return part;
  const int TL = threads / W;
  const size_t smem = sizeof(float) * TL * D;
  const dim3 grid(nsplit, BHkv), block(threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_R(R, {
    if (vs.scalar_type() == at::kHalf)
      pv3_kernel<half, RR><<<grid, block, smem, stream>>>(p.data_ptr<float>(), p.stride(0), vq.data_ptr<int32_t>(),
          reinterpret_cast<const half*>(vs.data_ptr<at::Half>()), reinterpret_cast<const half*>(vm.data_ptr<at::Half>()),
          part.data_ptr<float>(), D, W, Tv, Gd, group_size, chunk, BH);
    else if (vs.scalar_type() == at::kBFloat16)
      pv3_kernel<__nv_bfloat16, RR><<<grid, block, smem, stream>>>(p.data_ptr<float>(), p.stride(0),
          vq.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(vs.data_ptr<at::BFloat16>()),
          reinterpret_cast<const __nv_bfloat16*>(vm.data_ptr<at::BFloat16>()), part.data_ptr<float>(), D, W, Tv, Gd,
          group_size, chunk, BH);
    else TORCH_CHECK(false, "scales must be fp16 / bf16");
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return part;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk3", &qk3, "packed 3-bit K (HQQ bitpack along D): fp32 scaled logits (E-0051)");
  m.def("pv3", &pv3, "packed 3-bit V (HQQ bitpack along D): split-K fp32 partial outputs (E-0051)");
}
