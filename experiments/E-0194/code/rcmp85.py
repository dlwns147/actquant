"""rcmp85.py = rcmp78.py with the arrays of RES85.npz (step 85; ZERO = no extra loss = cmp191.py). rcmp78.py (step 78; arrays of RES78.npz) = rcmp194.py (step 36) = cmp191.py (weak writes compensated) + res194b.py's extra loss of old content (column scales of the stored matrix times 1 + x, no bytes), the loss of a row only WHILE THINKING when meta.gate = 1 (0 = always): m[row] is 1 until </think> (248069) is the newest token, then 0; one tensor written in place, so the CUDA graph sees it; acc counts inside the graph. meta.res = array of out/coef/RES85.npz"""
import sys,json,numpy as np,torch
P='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[P+'E-0191/code',P+'E-0190/code']
import cmp191 as C
BN=C.BN;arg=lambda n:sys.argv[sys.argv.index(n)+1];R=json.load(open(arg('--spec')))['rows'];Z=np.load('/SSD/actquant_rloop/E-0191/out/coef/RES85.npz');X=np.stack([Z[x['meta']['res']] for x in R]).astype(np.float32);GT=np.array([x['meta']['gate'] for x in R]);assert (X<=0).all() and set(GT)<={0,1}
ORD={};FA={};MK={};b0=BN.EI.build;inst=BN.install;s0=None;ON=np.ones(len(R),bool);WANT=np.zeros(len(R))
def step_r(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a):
    i=ORD[j];x=d['aux']
    if j not in FA:
        assert x.dtype==torch.float16 and x.shape[0]==len(R)==m,(x.dtype,x.shape,len(R),m);f=torch.zeros(x.shape,device=x.device)
        for h,(b,co,ao,nb,na) in enumerate(L.heads):
            r=np.nonzero(X[:,i,h])[0]
            if len(r): assert b<16;nr=128*128//32 if b==2 else 128;f[torch.tensor(r,device=x.device),ao+nr:ao+na]=torch.tensor(X[r,i,h],device=x.device)[:,None]
        FA[j]=f if X[:,i].any() else None
    MK['acc'][i].add_(MK['m'])
    if FA[j] is not None: x.copy_(x.float().mul_(1+FA[j]*MK['m'].view(-1,*[1]*(x.dim()-1))))
    return s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a)
def install():
    global s0;inst();s0=BN.ls126.step_ls;assert s0 is C.step_cmp;BN.ls126.step_ls=step_r
def build(*a,**k):
    eng,c=b0(*a,**k);st0=eng.step
    def step(sl,t,m=None):
        S=sl.state['S']
        if not ORD: ORD.update({j:i for i,j in enumerate(S)});assert len(ORD)==24;dv=next(iter(S.values()))['aux'].device;MK.update(m=torch.ones(len(R),device=dv),acc=torch.zeros(24,len(R),device=dv))
        for r in range(len(R)):
            it=sl.items[r]
            if it is None: continue
            assert it['x']['rid']==R[r]['rid'],('row moved',r)
            if ON[r] and GT[r] and it['_gen'] and it['_gen'][-1]==248069: ON[r]=False;MK['m'][r]=0.
            WANT[r]+=ON[r]
        return st0(sl,t,m)
    eng.step=step;return eng,c
if __name__=='__main__':
    BN.install=install;BN.EI.build=build;BN.main();C.finish(arg('--out'));acc=MK['acc'].cpu().numpy();e=~ON;print(f"[rcmp194] rows {len(R)}, heads with loss {int((X!=0).any(0).sum())}, thinking ended {int(e.sum())}; writes under the loss, graph minus wanted, over those rows: {np.abs(acc[:,e]-WANT[e]).max() if e.any() else -1:.0f} at most",flush=True)
