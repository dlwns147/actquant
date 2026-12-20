#!/bin/bash
# E-0178 p5: no-numeric-change proof of the vllm113 shadow: T=608 (old code runs) with and without the shadow, same stream; compare dumps
R=/SSD/actquant_rloop/E-0178; source /SSD/actquant_rloop/E-0128/code/env128g.sh; cd $R
export CUDA_VISIBLE_DEVICES=0 P69_DTYPE=float32 TRITON_F32_DEFAULT=ieee E125_SYNC=1 E74_REPLAY=1 TRITON_CACHE_DIR=$R/triton_cap; unset P68_NOKV
for v in plain shadow; do
  SH=""; [ $v = shadow ] && SH=$R/code/shadow:
  mkdir -p $R/capcmp_$v $R/out/cmp_$v
  PYTHONPATH=${SH}/SSD/actquant_rloop/E-0128/code74:/SSD/actquant_rloop/E-0128/code69:$PYTHONPATH python3 -u $R/code/cap178.py --out $R/out/cmp_$v/o --stream $R/streams/stream0.pt --capdir $R/capcmp_$v --tag c --T 608 --val --dump-w > $R/logs/cmp_$v.log 2>&1; echo "$v rc $?"
done
python3 - <<'PY'
import torch,glob,os
R='/SSD/actquant_rloop/E-0178'
fa=sorted(os.listdir(R+'/capcmp_plain')); fb=sorted(os.listdir(R+'/capcmp_shadow')); print(len(fa),len(fb),fa==fb)
bad=0; n=0
def cmp(a,b,path=''):
    global bad,n
    if torch.is_tensor(a): n+=1; bad+= (not torch.equal(a,b)) ; return
    if isinstance(a,dict):
        for k in a: cmp(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        for i,(x,y) in enumerate(zip(a,b)): cmp(x,y,path+'/'+str(i))
for f in fa:
    cmp(torch.load(f'{R}/capcmp_plain/{f}',map_location='cpu'),torch.load(f'{R}/capcmp_shadow/{f}',map_location='cpu'))
print('tensors compared',n,'not bit-equal',bad)
PY
