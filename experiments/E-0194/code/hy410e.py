"""hy410e.py (step 410 e): WHY a smaller one-step error gives a larger KL. hy410.py imported, not edited; only looks. usage replay SPEC
At the start of every token, before the update, D = (M + P'U of the arm) - (exact state after the last token), by arm and width of the head now, divided by |S exact|^2 of the head:
 total   |D|^2        read   K |q'D|^2, q = this token's query (unit; = total if the query met the error like white noise)
 queue   sum |p_s|^2 |u_s|^2 (size of what the waiting writes hold; large against total state = cancelling vectors)
Mean over heads x tokens of the head's own ratio, and the median over heads x tokens in log10 bins; quarters of the text apart for the totals
READING (frozen before output), arm / P at 4, 3, 2 bit: total >= 1.2 = the one-step gain is lost by build-up (the added part comes back as a new error); total < 1 with read >= 1.2 = the correction moves error into what is read; total < 1 and read < 1 with a larger KL = neither, look at output"""
import sys,torch,numpy as np
import hy410 as Z
AC={}
class Layer(Z.Layer):
    def step(s,orig,q,k,v,g,b,kw):
        a=1
        for i,G in enumerate(s.G):
            if G.rule=='1':
                Q=Z.Y.heads(*(x[a:a+G.n] for x in(q,k,v,g,b)))[0];D=s.M[i]+s.P[i].transpose(-1,-2)@s.Q[i]-s.S0;n=(s.S0**2).sum((-2,-1)).clamp_min(1e-30);qn=(Q*Q).sum(-1).clamp_min(1e-30)
                x=torch.stack([(D*D).sum((-2,-1))/n,Z.K*((D*Q[...,None]).sum(-2)**2).sum(-1)/qn/n,((s.P[i]**2).sum(-1)*(s.Q[i]**2).sum(-1)).sum(-1)/n],-1).double()
                wd=s.wi(G,x.device);A=AC.setdefault('m',torch.zeros(len(G.names),5,4,device=x.device,dtype=torch.float64));A.index_add_(1,wd,torch.cat([x,torch.ones_like(x[...,:1])],-1));B=AC.setdefault('h',torch.zeros(3,len(G.names),5,161,device=x.device,dtype=torch.float64))
                j=((x.clamp_min(1e-12).log10()+6)*16).round().long().clamp(0,160)
                for c in range(3):
                    for r in range(len(G.names)): B[c,r].index_put_((wd,j[r,:,c]),torch.ones(1,device=x.device,dtype=torch.float64),accumulate=True)
            a+=G.n
        return super().step(orig,q,k,v,g,b,kw)
Z.X7.Layer=Layer
if hasattr(Z.Y,'Layer'): Z.Y.Layer=Layer
if __name__=='__main__':
    import json;nm=[a for a in json.load(open(Z.Y.A_+f'E-0191/specs/{sys.argv[2]}.json'))['arms'] if a.endswith('/1')];nm=Z.Grp('1',nm,'cpu').names;Z.EACH[0]=torch.compile(Z.each,dynamic=False);Z.X7.replay(sys.argv[2]);m=AC['m'].cpu().numpy();h=AC['h'].cpu().numpy();md=lambda x:10**((np.searchsorted(x.cumsum(),x.sum()/2))/16-6)
    for j,w in enumerate((8,6,4,3,2)):
        for i,a in enumerate(nm):
            if m[i,j,3]: print(f'[hy410e] {w} bit {a} | mean total {m[i,j,0]/m[i,j,3]:.4g} read {m[i,j,1]/m[i,j,3]:.4g} queue {m[i,j,2]/m[i,j,3]:.4g} | median total {md(h[0,i,j]):.3g} read {md(h[1,i,j]):.3g} queue {md(h[2,i,j]):.3g} | n {int(m[i,j,3])}',flush=True)
    print('[hy410] DONE',flush=True)
