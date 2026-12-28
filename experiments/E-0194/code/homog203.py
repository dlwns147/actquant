"""homog203.py: is the state codec scale-homogeneous (codec(aX) = a codec(X))? If so, keeping decay in a scalar outside the codes ('decay-separated state', ideas i2) stores the same state"""
import os,sys,torch,numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'proj200.py')).read()
sys.argv=['proj200.py','/SSD/actquant_rloop/E-0194/rec200/rec_cal_01.jsonl.rec_d2001S_R0.pt','/tmp/x.npz','24','80'];src=src.replace("cuda:0","cpu").replace("'cuda'","'cpu'")
exec(src[:src.index('def run(arm')])
g=torch.Generator().manual_seed(0);S=torch.randn(n,128,128)*torch.exp(torch.randn(n,128,1));t=torch.full((n,),1000)
for bw in(4,3,2):
    w_=w
    for al in(.999,.9,.37):
        b=torch.full((n,),bw)
        try: x=cod.q(S.to(dev),b.to(dev),w_,t.to(dev),psi);y=cod.q(al*S.to(dev),b.to(dev),w_,t.to(dev),psi)
        except Exception as e: print('err',e);raise
        print(bw,al,'max relative difference',float(((y[0]-al*x[0]).abs().amax()/x[0].abs().amax())),'mean',float((y[0]-al*x[0]).norm()/x[0].norm()))
