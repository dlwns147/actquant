"""res194b.py (step 23, arrays HF, DF of RES23.npz) = res194.py = br190.py + a chosen extra loss of OLD content in the real low-bit codec, bit widths unchanged (step 16): before every write the column scales of the stored matrix of head h in row r are multiplied by 1 + x[r, h] (x <= 0; meta.res names the array of out/coef/RES23.npz; D0 / HX = none). So the matrix M becomes (1 + x) M, the 8-write queue is not touched, no bytes are added. Rows stay where they start (all rows join at once; checked every step).
Env E194_CHK=1 (with --no-graph): measures on tokens 101-400, every 10th, per arm and head: a = least-squares share of the old matrix in (new state - exact write of the old effective state), and the size of the rest relative to the state"""
import os,sys,json,numpy as np,torch
sys.path.insert(0,'/SSD/actquant_rloop/work/rloop/experiments/E-0190/code')
import br190 as BN
arg=lambda n:sys.argv[sys.argv.index(n)+1];R=json.load(open(arg('--spec')))['rows'];Z=np.load('/SSD/actquant_rloop/E-0191/out/coef/RES23.npz');X=np.stack([Z[x['meta']['res']] if x['meta']['res'] in Z else np.zeros((24,32)) for x in R]).astype(np.float32);CHK=os.environ.get('E194_CHK')=='1';ORD={};FA={};CN={};CAP={};b0=BN.EI.build;inst=BN.install;s0=None;ACC={}
def step_r(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a):
    i=ORD[j]
    if j not in FA:
        x=d['aux'];assert x.dtype==torch.float16 and x.shape[0]==len(R)==m,(x.dtype,x.shape,len(R),m);f=torch.ones(x.shape,device=x.device)
        for h,(b,co,ao,nb,na) in enumerate(L.heads):
            r=np.nonzero(X[:,i,h])[0]
            if len(r): assert b<16;nr=128*128//32 if b==2 else 128;f[torch.tensor(r,device=x.device),ao+nr:ao+na]=torch.tensor(1+X[r,i,h],device=x.device)[:,None]
        FA[j]=f if X[:,i].any() else None;CN[j]=torch.zeros((),device=x.device)
    CN[j].add_(1)
    if CHK: CAP[j]=(kc.clone(),vc.clone(),gc.clone(),bc.clone(),l2)
    if FA[j] is not None: d['aux'].copy_(d['aux'].float().mul_(FA[j]))
    return s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a)
def install():
    global s0;inst();s0=BN.ls126.step_ls;BN.ls126.step_ls=step_r
def build(*a,**k):
    eng,c=b0(*a,**k);st0=eng.step;ss=eng.state_store
    def eff(d,j,rows,queue=True):
        e=BN.BR.B.eff_state(ss,d,j,rows)
        if queue: return e
        SF=BN.BR.B.SF;ia=torch.as_tensor(rows,device=ss.dev)
        for i in range(SF.M_PW): e=e-SF.fp8_vals(d['qp'][ia,i],d['qps'][ia,i])[...,:,None]*SF.fp8_vals(d['qv'][ia,i],d['qvs'][ia,i])[...,None,:]
        return e
    def step(sl,t,m=None):
        S=sl.state['S']
        if not ORD: ORD.update({j:i for i,j in enumerate(S)});assert len(ORD)==24
        for r in range(len(R)): assert sl.items[r] is None or sl.items[r]['x']['rid']==R[r]['rid'],('row moved',r)
        step.n+=1;go=CHK and step.n>100 and step.n%10==0;rows=[r for r in range(len(R)) if sl.items[r] is not None]
        if go: pre={j:(eff(d,j,rows),eff(d,j,rows,False)) for j,d in S.items()}
        lg=st0(sl,t,m)
        if go:
            for j,d in S.items():
                kc,vc,gc,bc,l2=CAP[j];n=len(R);k=kc.view(n,-1,128).float();k=k/(k.pow(2).sum(-1,keepdim=True)+1e-6).sqrt() if l2 else k;k=k.repeat_interleave(32//k.shape[1],1)[rows];g=gc.float().view(n,32)[rows].exp()[...,None,None];b=bc.float().view(n,32)[rows][...,None];v=vc.float().view(n,32,128)[rows]
                E,M=pre[j];N=g*E;N=N+(b*k)[...,None]*(v-(k[...,None,:]@N)[...,0,:])[...,None,:];D=eff(d,j,rows)-N;q=lambda x,y:(x*y).sum((-1,-2)).double().cpu();mm,dm,dd,nn=q(M,M),q(D,M),q(D,D),q(N,N)
                for z,r in enumerate(rows): A=ACC.setdefault(R[r]['meta']['res'],np.zeros((24,32,4)));A[ORD[j]]+=np.stack([mm[z],dm[z],dd[z],nn[z]],-1)
        return lg
    step.n=0;eng.step=step;build.s=step;return eng,c
if __name__=='__main__':
    BN.install=install;BN.EI.build=build;BN.main();c=[float(x) for x in CN.values()];print(f'[res194] layers {len(c)} steps {build.s.n} scaled {min(c):.0f} to {max(c):.0f}; arms',{n:int(sum(x['meta']['res']==n for x in R)) for n in {x['meta']['res'] for x in R}},flush=True);assert len(c)==24 and min(c)>=build.s.n-2
    if CHK:
        np.savez(arg('--out')+'.chk.npz',**ACC);w=lambda n,T:(ACC[n][...,1]/ACC[n][...,0])[T];rs=lambda n,T:np.sqrt(np.maximum(ACC[n][...,2]-ACC[n][...,1]**2/ACC[n][...,0],0)/ACC[n][...,3])[T]
        for nm,T in(('the 77',Z['S77']<0),('all other',Z['S77']==0)):
            for n in ACC: print(f'[res194] {nm:9} arm {n:5} old content per write: median {np.median(w(n,T)):+.4f} (asked extra {np.median(Z[n][T]) if n in Z else 0:+.4f}), rest of the error {np.median(rs(n,T)):.4f}',flush=True)
