"""grp141.py: per-head retention and the two groups of step 141; imported by mk141.py and pred141.py. Record: E-0194/law/U8u.jsonl.gain.npz, gram of (M0, D, E, em) over 16 calibration texts with the state at 8 bit + queue + compensation.
D = A - M0 = what the exact recursion takes from the stored matrix in one write, so a_h = 1 + <M0, D> / <M0, M0> = the share of its content head h keeps a write (energy weighted; E-0194's 'memory' is 1 / (1 - a_h), there from HX1017's run).
Groups inside each layer: slow = largest a_h, fast = smallest, 11, 11, 10 heads in layers l % 3 = 0, 1, 2: 256 = a third of 768 each.
np_ = group NP: as many heads in every layer, drawn (default_rng(1041)) from those NOT among the 58 heads that step 103c protects (6 bit in plan U4S)"""
import numpy as np,os
R='/SSD/actquant_rloop/' if os.path.isdir('/SSD/actquant_rloop/E-0194') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
gram=lambda n:np.load(R+f'E-0194/law/{n}u.jsonl.gain.npz')['gram'].astype(float).sum(0)
def keep(n='U8'): g=gram(n);return np.clip(1+g[...,0,1]/g[...,0,0],0,1-1e-4)
def groups(a):
    S=np.zeros((24,32),bool);F=S.copy()
    for l in range(24): k=10+(l%3<2);o=np.argsort(a[l],kind='stable');F[l,o[:k]]=True;S[l,o[-k:]]=True
    assert S.sum()==F.sum()==256 and not (S&F).any() and (S.sum(1)==F.sum(1)).all();return S,F
def prot():
    import torch;p=torch.load(R+'E-0194/U4S.pt',map_location='cpu',weights_only=False)['plan'];P=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)==6;assert P.sum()==58;return P
def np_(P):
    g=np.random.default_rng(1041);N=np.zeros((24,32),bool)
    for l in range(24): N[l,g.choice(np.where(~P[l])[0],10+(l%3<2),False)]=True
    assert N.sum()==256 and not (N&P).any();return N
