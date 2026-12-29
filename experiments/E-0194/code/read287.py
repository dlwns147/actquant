"""read287.py (host): step 287, frozen test: do the direct row prices forecast step 286's measured one-cut damages? Then the queue with them against X. Form price = X's width price + rows' s^2 / 2 a token (additive; step 286: Kr 11.8 + Kb 2.4 against K 12.8)"""
import glob,contextlib,io,numpy as np,mk286 as K;Q=K.Q;S=Q.S
z=[np.load(f) for f in sorted(glob.glob(S.O+'p287_B_*.npz'))];s=np.concatenate([a['s'] for a in z],1);print('texts',s.shape)      # layer, text, 10, 32
s=s.transpose(1,2,0,3).reshape(s.shape[1],2,5,768);P2=(s**2).mean(0)/2/2048;R5=[112,96,80,64,48]
ME=dict(R=0,W=43.2,K=12.77,Kr=11.81,Kb=2.36,E=5.03,Er=5.06,Eb=1.18,Er1=4.51,Er2=1.69)
def pr(o,s2=None):
    p=P2[o] if s2 is None else s2;r=np.concatenate([np.zeros((1,768)),p]);return np.maximum.accumulate(r,0)     # rows 128 ..: [6, 768]
if __name__=='__main__':
    for o,nm in((0,'energy order'),(1,'effect order')):
        r=pr(o);print(nm,'all heads at',{q:round(1e3*r[i+1].sum(),1) for i,q in enumerate(R5)},'m nats a token; halves of the texts, rank correlation at 64: %.2f'%np.corrcoef(*[np.argsort(np.argsort((s[a::2,o,3]**2).mean(0))) for a in(0,1)])[0,1])
    r=pr(0);W=[2,3,4,6,8]
    print('plan  forecast = bits + rows | measured less .7 floor')
    for n,q in K.P.items():
        a=1e3*sum(Q.st[i,W.index(b)] for i,(b,_) in enumerate(q));c=1e3*sum(r[Q.ROWS.index(v),i] for i,(_,v) in enumerate(q));m=ME[n]-.7;print(f'{n:4s} {a+c:6.2f} = {a:5.2f} + {c:5.2f} | {m:6.2f}'+(f'  ratio {(a+c)/m:.2f}' if m>0 else ''))
