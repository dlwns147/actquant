"""redo193.py: does the text do old work again? share of 8-token pieces already written before, at FIXED token windows (length cannot explain it). (a) step 1 forks; (b) state arms of E-0192 (200 prompts x 2 seeds, free from the start)."""
import json, os, numpy as np
from multiprocessing import Pool
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0191/calls/c_out/'
def red(g,W,n=8):
    s=set();h=np.zeros(max(0,len(g)-n),bool)
    for i in range(len(h)):
        x=tuple(g[i:i+n]);h[i]=x in s;s.add(x)
    return [h[a:b].mean() if len(h)>=b else np.nan for a,b in W]
def boot(d,G,seed=0):
    U=sorted(set(G));IX=[[i for i,g in enumerate(G) if g==u] for u in U];s=np.array([np.nansum(d[i]) for i in IX]);n=np.array([np.sum(~np.isnan(d[i])) for i in IX]);j=np.random.default_rng(seed).integers(0,len(U),(4000,len(U)));b=s[j].sum(1)/n[j].sum(1);return '%+.1f [%.1f, %.1f]'%tuple(100*np.array([np.nanmean(d),*np.percentile(b,(2.5,97.5))]))
W2=[(1024,4096),(4096,8192),(8192,16000)]
def job(f): return [(r['rid'],r.get('group'),bool(r['stopped']),red(r['gen'],W2)) for r in map(json.loads,open(f))]
def jobf(f): return [(r['rid'],r['group'],bool(r['stopped']),red(r['gen'],[(r['t_b'],r['t_b']+w) for w in (512,1024,2048)])) for r in map(json.loads,open(f))]
if __name__=='__main__':
    P=Pool(8);A=['NOSW','BULK','FWD','BWD'];R=dict(zip(A,P.map(jobf,[D+f'E-0193/out/fork_{a}.jsonl' for a in A])));G=[x[1] for x in R['NOSW']];V={a:np.array([x[3] for x in sorted(R[a])],float) for a in A};G=[x[1] for x in sorted(R['NOSW'])]
    print('(a) after the KV switch, first 512 / 1024 / 2048 free tokens, texts still open then')
    for a in A: print(a,(100*np.nanmean(V[a],0)).round(1),'' if a=='NOSW' else ['- NOSW '+boot(V[a][:,i]-V['NOSW'][:,i],G) for i in range(3)])
    z=np.array([not x[2] for x in sorted(R['NOSW'])]);q=np.concatenate([V[a][:,1] for a in A]);cl=np.concatenate([[x[2] for x in sorted(R[a])] for a in A]);k=~np.isnan(q);print('texts that later end vs do not, redo share in the first 1,024 free tokens:',(100*q[k&cl]).mean().round(1),(100*q[k&~cl]).mean().round(1))
    F=dict(exact='EE_%d',HX1017='RSR_%d',W5S='W5S_%d',DB7='DBR_%d',W5S_cured='W5S_u2_%d',HX_cured='HX1017_u2_%d',DB7_cured='DB7_u1_%d',DB7_2bit_exact='DB7N8_%d',DB7_other_exact='DB7H8_%d');E=[(a,k,(C if 'cured' in a or '2bit' in a or 'other' in a else D+'E-0190/out/d/')+f%k+'.jsonl') for a,f in F.items() for k in (0,1)];E=[e for e in E if os.path.exists(e[2])];Q=P.map(job,[e[2] for e in E],chunksize=1);S={}
    for (a,k,_),r in zip(E,Q):
        for x in r: S[a,k,x[1]]=x
    I=sorted({(k,g) for a,k,g in S if a=='exact'});print('(b) state arms, tokens 1-4K / 4-8K / 8-16K; closed %; difference from exact on the same prompt and seed')
    ex=np.array([S['exact',k,g][3] for k,g in I],float)
    for a in F:
        J=[i for i,(k,g) in enumerate(I) if (a,k,g) in S];v=np.array([S[(a,)+I[i]][3] for i in J],float)
        if len(J): print(a,len(J),'closed %.1f'%(100*np.mean([S[(a,)+I[i]][2] for i in J])),(100*np.nanmean(v,0)).round(1),[boot(v[:,c]-ex[J][:,c],[I[i][1] for i in J]) for c in range(3)] if a!='exact' else '')
