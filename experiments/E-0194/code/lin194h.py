"""lin194h.py (step 56) = lin194b.py by head: loss of old content a multiplied by m[layer, row, head]: before </think> 1 (or only meta.only heads, if given), from </think> (248069) on 0 in the heads of meta.keep ([layer, head] pairs) as well"""
import sys,json,numpy as np,torch
sys.path[:0]=['/SSD/actquant_rloop/work/rloop/experiments/E-0191/code','/SSD/actquant_rloop/work/rloop/experiments/E-0190/code'];import lin191 as L1
R=json.load(open(sys.argv[sys.argv.index('--spec')+1]))['rows'];n_=len(R);MK={};ON=np.ones(n_,bool);W0=np.ones((24,n_,32),np.float32);W1=W0.copy();NS=np.zeros((2,n_));assert not L1.CO['b'].any() and not L1.CO['c'].any()
for r,x in enumerate(R):
    if x['meta'].get('only') is not None:
        W0[:,r]=0
        for l,h in x['meta']['only']: W0[l,r,h]=1
    W1[:,r]=W0[:,r]
    for l,h in x['meta'].get('keep',[]): W1[l,r,h]=0
def step_lin(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a):
    f=d['f32'];n,H=f.shape[:2];assert f.shape[2:]==(128,128) and n==m==n_ and H==32;dev=f.device;i=L1.ORD[j]
    if j not in L1.ST: L1.ST[j]=dict(P=torch.zeros(n*H,L1.M_,128,device=dev),V=torch.zeros(n*H,L1.M_,128,device=dev),**{x:torch.tensor(L1.CO[x][i],device=dev).repeat(n) for x in 'abc'})
    q=L1.ST[j];MK['acc'][i].add_(MK['m'][i]);Sb=f.reshape(n*H,128,128).clone();r=L1.s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a)
    k=kc.reshape(n,-1,128).float();k=k/(k.pow(2).sum(-1,keepdim=True)+1e-6).sqrt() if l2 else k;k=k.repeat_interleave(H//k.shape[1],1).reshape(n*H,128)
    L1.law(Sb,f.view(n*H,128,128),q['P'],q['V'],k,gc.reshape(-1).float().exp(),bc.reshape(-1).float(),vc.reshape(n*H,128).float(),q['a']*MK['m'][i].reshape(-1),q['b'],q['c'],(d['mode']==0).float().repeat_interleave(H));return r
b1=L1.build
def build(*a,**k):
    eng,ctx=b1(*a,**k);st=eng.step
    def step(sl,t,m=None):
        dv=next(iter(sl.state['S'].values()))['f32'].device
        if not MK: MK.update(m=torch.tensor(W0,device=dv),acc=torch.zeros(24,n_,32,device=dv))
        for r in range(n_):
            it=sl.items[r]
            if it is None: continue
            assert it['x']['rid']==R[r]['rid'],('row moved',r)
            if ON[r] and it['_gen'] and it['_gen'][-1]==248069: ON[r]=False;MK['m'][:,r]=torch.tensor(W1[:,r],device=dv)
            NS[int(ON[r]),r]+=1
        return st(sl,t,m)
    eng.step=step;return eng,ctx
if __name__=='__main__':
    L1.BN.ls126.step_ls=step_lin;L1.BN.EI.build=build;L1.BN.main();acc=MK['acc'].cpu().numpy();w=W0*NS[1][None,:,None]+W1*NS[0][None,:,None];e=acc-w;print(f"[lin194h] {L1.PLAN} rows {n_}; thinking ended {int((~ON).sum())}; graph minus wanted: smallest {e.min():.0f}, largest {e.max():.0f} (rows that ended early go on idle); in heads that must never lose {acc[(W0==0)].max() if (W0==0).any() else 0:.0f}; heads kept only after </think>, rows, largest excess {(e[(W0==1)&(W1==0)].max() if ((W0==1)&(W1==0)).any() else 0):.0f}",flush=True)
