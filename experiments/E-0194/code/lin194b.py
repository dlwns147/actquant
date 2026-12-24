"""lin194b.py (step 55) = lin191.py (exact state + mean law of E191_LIN) with the loss of old content a multiplied by m[row, layer]: 1 until </think> (248069) is the newest token of the row, then 0 in the layers of meta.off. One tensor written in place (the CUDA graph sees it); acc sums m inside the graph and is compared with the wanted count"""
import sys,json,numpy as np,torch
sys.path[:0]=['/SSD/actquant_rloop/work/rloop/experiments/E-0191/code','/SSD/actquant_rloop/work/rloop/experiments/E-0190/code'];import lin191 as L1
R=json.load(open(sys.argv[sys.argv.index('--spec')+1]))['rows'];MK={};ON=np.ones(len(R),bool);WANT=np.zeros((24,len(R)));CUR=np.ones((24,len(R)));assert not L1.CO['b'].any() and not L1.CO['c'].any()
def step_lin(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a):
    f=d['f32'];n,H=f.shape[:2];assert f.shape[2:]==(128,128) and n==m==len(R);dev=f.device;i=L1.ORD[j]
    if j not in L1.ST: L1.ST[j]=dict(P=torch.zeros(n*H,L1.M_,128,device=dev),V=torch.zeros(n*H,L1.M_,128,device=dev),**{x:torch.tensor(L1.CO[x][i],device=dev).repeat(n) for x in 'abc'})
    q=L1.ST[j];MK['acc'][i].add_(MK['m'][i]);Sb=f.reshape(n*H,128,128).clone();r=L1.s0(GS,s,j,qc,kc,vc,gc,bc,o,L,d,SS,l2,m,*a)
    k=kc.reshape(n,-1,128).float();k=k/(k.pow(2).sum(-1,keepdim=True)+1e-6).sqrt() if l2 else k;k=k.repeat_interleave(H//k.shape[1],1).reshape(n*H,128)
    L1.law(Sb,f.view(n*H,128,128),q['P'],q['V'],k,gc.reshape(-1).float().exp(),bc.reshape(-1).float(),vc.reshape(n*H,128).float(),q['a']*MK['m'][i].repeat_interleave(H),q['b'],q['c'],(d['mode']==0).float().repeat_interleave(H));return r
b1=L1.build
def build(*a,**k):
    eng,ctx=b1(*a,**k);st=eng.step
    def step(sl,t,m=None):
        n=len(R);dv=next(iter(sl.state['S'].values()))['f32'].device
        if not MK: MK.update(m=torch.ones(24,n,device=dv),acc=torch.zeros(24,n,device=dv))
        for r in range(n):
            it=sl.items[r]
            if it is None: continue
            assert it['x']['rid']==R[r]['rid'],('row moved',r)
            if ON[r] and it['_gen'] and it['_gen'][-1]==248069:
                ON[r]=False
                for l in R[r]['meta']['off']: MK['m'][l,r]=0.;CUR[l,r]=0
            WANT[:,r]+=CUR[:,r]
        return st(sl,t,m)
    eng.step=step;return eng,ctx
if __name__=='__main__':
    L1.BN.ls126.step_ls=step_lin;L1.BN.EI.build=build;L1.BN.main();acc=MK['acc'].cpu().numpy();print(f"[lin194b] {L1.PLAN} rows {len(R)} layers {len(L1.ST)}; thinking ended {int((~ON).sum())}; writes under the loss, graph minus wanted, largest over rows and layers {np.abs(acc-WANT).max():.0f}; wanted from {WANT.min():.0f} to {WANT.max():.0f}",flush=True)
