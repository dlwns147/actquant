"""fork194b.py LAW: step 13b, 2 x 2 at the stated answer. k_EX, k_LAW, v_LAW_pre, v_LAW_post: closed within 128 / 256 / 512 / 1,024 free tokens, share of the full gain, prefix checks"""
import json,sys,os,numpy as np
from multiprocessing import Pool
D='/SSD/actquant_rloop/E-0191/out/f/';W=sys.argv[1];N={'exact':'k_EX','law':f'k_{W}','pre':f'v_{W}_pre','post':f'v_{W}_post'};TT=(128,256,512,1024)
def load(n):
    o={}
    for l in open(D+n+'.jsonl'):
        r=json.loads(l);b=r['t_b'];f=r['gen'][b:];c=f.index(248069) if 248069 in f else 10**9;L=np.array([x[1] for x in r['st']],float);k=len(r['gen'])-len(L);o[r['rid']]=(r['group'],[c<t for t in TT],L[:b-k-1],b)
    return o
if __name__=='__main__':
    N={a:n for a,n in N.items() if os.path.exists(D+n+'.jsonl.info.json')};Z=dict(zip(N,Pool(4).map(load,N.values())));K=sorted(set.intersection(*[set(z) for z in Z.values()]));G=sorted({Z['exact'][k][0] for k in K});j=np.random.default_rng(0).integers(0,len(G),(4000,len(G)));C={a:100*np.array([np.mean([z[k][1] for k in K if z[k][0]==g],0) for g in G]) for a,z in Z.items()};print(W,'rows',len(K),'prompts',len(G))
    for a,ref in(('post','exact'),('pre','law'),('pre','exact'),('post','law')):
        if a in Z: d=[np.median(abs(Z[a][k][2]-Z[ref][k][2])) for k in K];print(f'prefix log p(close): {a} against {ref}, median over rows of the median abs difference {np.nanmedian(d):.4f}, worst {np.nanmax(d):.3f} (only the last tokens before the cut are saved)')
    for i,t in enumerate(TT):
        e=C['exact'][:,i];g=C['law'][:,i]-e;print(f'within {t}: exact {e.mean():.1f}',*[f"| {a} {C[a][:,i].mean():.1f} ({(C[a][:,i]-e).mean():+.1f} [%.1f, %.1f])"%tuple(np.percentile((C[a][:,i]-e)[j].mean(1),[2.5,97.5])) for a in Z if a!='exact'],*[f"| share {a} {(C[a][:,i]-e).mean()/g.mean():.2f} [%.2f, %.2f]"%tuple(np.percentile((C[a][:,i]-e)[j].mean(1)/np.where(abs(g[j].mean(1))<1e-9,np.nan,g[j].mean(1)),[2.5,97.5])) for a in('pre','post') if a in Z])
