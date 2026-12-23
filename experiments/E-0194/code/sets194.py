"""sets194.py q|s: steps 6c / 6d. Per head set (or source) the summed close hazard over the thinking of the 32 forced texts against 'none': log ratio, share of the full one ('all' | 'full'), text bootstrap; own-token log p change; replay check"""
import json,sys,numpy as np
from multiprocessing import Pool
D='/SSD/actquant_rloop/E-0191/';K=sys.argv[1];N=4 if K=='q' else 2;FU='all' if K=='q' else 'full'
XL=int(__import__('os').environ.get('XL',0)) # 1: without the last position (the text's own </think>), as grad194 / patch194
def load(c):
    S={x['rid']:x['meta'] for x in json.load(open(D+f'specs/{K}_{c}.json'))['rows']};o=[]
    for l in open(D+f'out/f/{K}_{c}.jsonl'):
        r=json.loads(l);m=S[r['rid']];s=np.array(r['st'],float)[:(m['think'] or len(r['gen']))-XL];o.append((m.get('textid') or m['src'],m['set'],float(np.exp(s[:,1]).sum()),float(np.exp(s[2048:,1]).sum()),s[:,0],float(s[:,1].mean()),m.get('ntok'),r['group']))
    return o
if __name__=='__main__':
    with Pool(N) as p: A=sum(p.map(load,range(N)),[])
    X=sorted({a[0] for a in A});U=list(dict.fromkeys(a[1] for a in A));H={(a[0],a[1]):a for a in A};print('texts',len(X),'sets',len(U));EE={}
    for l in open('/SSD/actquant_rloop/E-0190/out/d/EE_0.jsonl'):
        i=l.index('"group"');g=json.loads('{'+l[i:l.index(',',i)]+'}')['group']
        if any(H[x,'none'][7]==g for x in X): EE[g]=np.array([s[0] for s in json.loads(l)['st']],float)
    d=[np.median(abs(H[x,'none'][4]-EE[H[x,'none'][7]][:len(H[x,'none'][4])])[:-1]) for x in X];print('replay check none vs saved: median',np.median(d).round(4),'worst',np.max(d).round(4))
    M={u:np.array([H[x,u][2] for x in X]) for u in U};j=np.random.default_rng(0).integers(0,len(X),(4000,len(X)));e=M['none'];lr=lambda u,k=None:np.log(M[u].sum()/e.sum()) if k is None else np.log(M[u][k].sum(1)/e[k].sum(1));f,fb=lr(FU),lr(FU,j);R=[]
    for u in U:
        if u=='none': continue
        b=lr(u,j);R.append((lr(u),u,np.percentile(b,[2.5,97.5]),lr(u)/f,np.percentile(b/fb,[2.5,97.5]),np.mean([np.log(H[x,u][2]/H[x,'none'][2]) for x in X]),np.mean(M[u]>e),np.mean([H[x,u][5]-H[x,'none'][5] for x in X]),np.mean(np.concatenate([H[x,u][4]-H[x,'none'][4] for x in X])),np.mean([H[x,u][6] or 0 for x in X])))
    for v,u,c,s,cs,mt,up,te,lp,nt in sorted(R,reverse=True): print(f'{u:7} log ratio {v:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] = x{np.exp(v):.2f} | share {s:+.2f} [{cs[0]:+.2f}, {cs[1]:+.2f}] | mean over texts {mt:+.3f}, up {up:.2f} | mean log p(close) {te:+.3f} | own tokens {lp:+.4f}'+(f' | source tokens {nt:.0f}' if K=='s' else ''))
    if K=='q': z=[r for r in R if r[1]!='all'];print('sum of the 22 single effects',round(sum(r[0] for r in z),3),'against all together',round(f,3))
    else:
        for a,b in(('doubt','match'),('prompt','match'),('rest','doubt')): q=(lr(a,j)-lr(b,j))/fb;print(f'share({a}) - share({b}) {(lr(a)-lr(b))/f:+.2f} [{np.percentile(q,2.5):+.2f}, {np.percentile(q,97.5):+.2f}]')
        print('prompt + doubt + rest',round((lr('prompt')+lr('doubt')+lr('rest'))/f,2),'of full')
