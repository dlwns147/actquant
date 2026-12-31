#!/bin/bash
# k359.sh (inside a container of our image; /usr_search = the user's search/ read only): builds the user's kernel as it is and a copy whose OUTPUT is float (three text changes, asserted), then km359.py
set -e; C=$(cd "$(dirname "$0")" && pwd); export K32=/tmp/k32 PYTHONDONTWRITEBYTECODE=1; mkdir -p $K32/a $K32/b; cp -r /usr_search/quant/kivi_utils/{setup.py,csrc} $K32/a/; cp -r $K32/a/* $K32/b/
python3 - <<'P'
import re
f='/tmp/k32/b/csrc/gemv_cuda.cu';t=open(f).read();i=t.index('template <typename T>\n__global__ void bgemv4_kernel_outer_dim');h,b=t[:i],t[i:]
def r(a,c,n):
    global b;k=b.count(a);assert k==n,(a,k);b=b.replace(a,c)
r('const T* _scale, T* _outputs,','const T* _scale, float* _outputs,',3)
r('    T* outputs = _outputs','    float* outputs = _outputs',3)
r('outputs[oc_idx] = from_float_t(psum[i], T{});','outputs[oc_idx] = psum[i];',3)
r('const T* scaling_factors, T* out_feats','const T* scaling_factors, float* out_feats',1)
r('torch::TensorOptions().dtype(_in_feats.dtype())','torch::TensorOptions().dtype(at::kFloat)',1)
r('reinterpret_cast<half*>(_out_feats.data_ptr<at::Half>())','_out_feats.data_ptr<float>()',1)
r('reinterpret_cast<__nv_bfloat16*>(_out_feats.data_ptr<at::BFloat16>())','_out_feats.data_ptr<float>()',1)
open(f,'w').write(h+b);s=open('/tmp/k32/b/setup.py').read();open('/tmp/k32/b/setup.py','w').write(s.replace('"kivi_gemv"','"kivi_gemv32"'))
P
for z in a b; do (cd $K32/$z && python3 setup.py build_ext --build-lib $K32 > $K32/$z.log 2>&1) || { tail -n 30 $K32/$z.log; exit 1; }; done; ls $K32
for a in "bf16 4" "bf16 2" "fp16 4"; do python3 -u $C/km359.py $a; done
