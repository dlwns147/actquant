"""pairsx.py: the ONE reader of paired real-queue replays (KL column 2 of .sx.npz). Every pair is summed from the base arm's first cut (or a later share of the span) to min(end of both, class limit, the REFERENCE's own first cut):
reviews 1230-0945 and 1230-1545 found the reference cut inside the window twice. info[rid] = [end, first cut] in new tokens; the reference arm is 'R'."""
import json,numpy as np
LIM=dict(N4=5120,N8=12288);D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
def load(stem,info,tag,parts=range(1,9),ext='.jsonl.sx.npz',ref='R'):
    I=json.load(open(info));M={};rc={}
    for k in parts:
        z=np.load(f'{D}{stem}{k}{ext}')
        for f in z.files:
            if tag not in f: continue
            q,a=f[:-2].split(tag)
            if a==ref: rc[q]=I[f][1]
            elif a[1:3] not in LIM: continue  # a reference row that is no arm (E, exact state)
            else: e,t=I[f];M.setdefault(a,{})[q]=(z[f][:,2],t,min(e,LIM[a[1:3]]))
    return M,rc
def ratio(M,rc,u,v,lo=0.,clean=True,t0=None):
    G=sorted(set(M[u])&set(M[v]));x=[];y=[];cut=0
    for g in G:
        a,t,e=M[v][g];b,_,e2=M[u][g];t=M[t0][g][1] if t0 else t;E=min(e,e2)
        if clean and rc[g]<E: cut+=E-rc[g];E=rc[g]
        s=t+int(lo*max(0,E-t));x.append(a[s:E].sum());y.append(b[s:E].sum())
    x,y=np.array(x),np.array(y);i=np.random.default_rng(0).integers(0,len(G),(20000,len(G)));r=y[i].sum(1)/x[i].sum(1);return y.sum()/x.sum(),*np.quantile(r,[.025,.975]),len(G),cut
def show(M,rc,pairs,t0=None):
    for c in('N4','N8'):
        for u,v in pairs:
            for nm,lo in(('whole span',0.),('last half',.5)):
                r=ratio(M,rc,u+c+'_50',v+c+'_50',lo,True,t0 and t0+c+'_50');o=ratio(M,rc,u+c+'_50',v+c+'_50',lo,False,t0 and t0+c+'_50');print(c,u,'/',v,nm,'%.3f [%.3f, %.3f]'%r[:3],'texts',r[3],'| past the reference\'s cut: %d tokens dropped, with them %.3f'%(r[4],o[0]))
