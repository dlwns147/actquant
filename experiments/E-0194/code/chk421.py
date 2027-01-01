import torch,re,hy421 as h
s=open('win179.py').read();FQ=None
import glob
ns=dict(torch=torch,BF=torch.bfloat16);i=s.index('def code(');j=s.index('w0=lambda');exec(s[i:j],ns)
def fq(x,role,w):
    t=(x.transpose(1,2) if role=='K' else x).float();q=t.reshape(*t.shape[:-1],-1,128);return (lambda y:(y.transpose(1,2) if role=='K' else y))(h.mm(q,w).reshape(t.shape))
ns['g']={'FQ':fq};torch.manual_seed(0);x=torch.randn(4,256,256).bfloat16()
for r in 'KV':
    y=ns['code'](x,r,4);a=[y]
    for w in(3,2): y=ns['lowered'](y,r,w);a.append(y)
    for w,y in zip((4,3,2),a): c=h.code(x,r,[w]*4);print(r,w,'largest difference from win179 chain',float((c-y.float()).abs().max()),'relative squared',float((c-y.float()).square().mean()/(c-x.float()).square().mean()))
