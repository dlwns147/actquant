"""test102.py (CPU): price102.py's window sums must not depend on where the 64-token segments are cut (16 against 64), every write of the window is taken, texts of unequal length share a batch"""
import os;os.environ['WIN']='12'
import numpy as np,types,torch,price102 as Q
def go(sg):
    import grad194 as G;from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as M
    G.SG=sg;Q.setup(G,X,0);a=G.run(m,X,z0,True,'N')[1];return Q.S75.acc.clone(),a,[sorted(p) for p in Q.S75.pos]
src=open(Q.__file__).read();i=src.index('def tiny():');b=src[i:src.index("    S=[l.linear_attn",i)].replace('def tiny():','def tinym():')+"    return G,m,X\n"
exec(compile(b,'tiny','exec'),Q.__dict__);G,m,X=Q.tinym();X[1]['hist']=X[1]['hist'][:31];X[1]['meta'].pop('think',None);X[0]['meta'].pop('think',None);z0=np.zeros((3,24,32),np.float32)
r=[go(s) for s in(64,16)];print('windows',[(p[0],p[-1],len(p)) for p in r[0][2]],'N',r[0][1],r[1][1]);assert r[0][2]==r[1][2] and all(p==list(range(p[0],p[-1]+1)) for p in r[0][2])
n=Q.NAMES.index
for q in('n','LR','Le','Le2','L2e2','R2','e2'): x,y=(z[0][...,n(q)] for z in r);d=float((x-y).abs().max()/x.abs().max());print(q,d);assert d<1e-3
print('ALL PASS')
