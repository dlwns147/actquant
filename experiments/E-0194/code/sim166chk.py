"""sim166chk.py (numpy): how often does joint166u.py's own check 'KV in the window is not at its width' fire on groups that WERE stored at 2 bit? Same rtn in FP32, groups of 128 normal values. off > .1 = alarm"""
import numpy as np
def rtn(t,b=2):
    lo,hi=t.min(-1,keepdims=True),t.max(-1,keepdims=True);s=np.maximum((hi-lo)/np.float32(2**b-1),np.float32(1e-12));z=np.round(-lo/s);return (np.clip(np.round(t/s)+z,0,2**b-1)-z)*s
g=np.random.default_rng(0);N=0;A=[]
for _ in range(300):
    y=rtn(g.standard_normal((20000,128),dtype=np.float32));y=y*(1+g.standard_normal(y.shape,dtype=np.float32)*np.float32(1e-3));lo,hi=y.min(-1),y.max(-1);s=(hi-lo)/3;o=np.abs(y-rtn(y)).max(-1)/s;N+=len(o);A+=o[o>.1].tolist()
print('groups',N,'alarms',len(A),[round(float(a),4) for a in A[:8]],'| groups looked at in one run: 381 looks x 256 tokens x 4 heads x 2 =',381*256*8,'expected alarms',round(len(A)/N*381*256*8,2))
