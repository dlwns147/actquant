"""lin194p.py (step 29) = lin194s.py in FREE generation + a check at steps 5, 100, 500: rows whose source is everything (prompt 1, all tokens) must have shadow C = state S; for the others the norm of C relative to S is printed"""
import torch,lin194s as N
L=N.L1;b1=L.build;full=[r for r,x in enumerate(N.R) if x['meta']['prompt'] and x['meta']['src']]
def build(*a,**k):
    eng,ctx=b1(*a,**k);st=eng.step;C=dict(n=0)
    def step(sl,t,m=None):
        S=sl.state['S'];lg=st(sl,t,m);C['n']+=1
        if C['n'] in(5,100,500):
            e=[];o=[]
            for j,d in S.items():
                q=L.ST.get(j)
                if q is None or q['r'].numel()==0: continue
                f=d['f32'];F=f.view(f.shape[0],f.shape[1],128,128)[q['r'],q['h']];on=(d['mode']==0)[q['r']];f0=torch.tensor([int(x) in full for x in q['r']],device=f.device);n=F.flatten(1).norm(dim=1).clamp_min(1e-9)
                if (on&f0).any(): e.append(((q['C']-F).flatten(1).norm(dim=1)/n)[on&f0].max())
                if (on&~f0).any(): o.append((q['C'].flatten(1).norm(dim=1)/n)[on&~f0].median())
            print(f"[lin194p] step {C['n']}: whole-source rows |C-S|/|S| max {float(max(e)) if e else float('nan'):.2e}; other rows |C|/|S| median {float(torch.stack(o).median()) if o else float('nan'):.3f}",flush=True)
        return lg
    eng.step=step;return eng,ctx
if __name__=='__main__':
    L.BN.ls126.step_ls=N.step_lin;L.BN.EI.build=build;L.BN.main();print(f'[lin194p] {L.PLAN} rows {len(N.R)} layers {len(L.ST)}',flush=True)
