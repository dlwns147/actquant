"""score82.py grade (container, after ref82 ends) | read (host): the 634 items split by the wholly uncompressed original (user 12-25; corrected after partner p35). grade: ref82_{1,2} graded by score169.py as every arm -> pu_REF_{task}, pu_REF2_{task}. read: for the original and every arm the SAME three events by 8,192 and by 16,384 tokens: thinking closed, answer finished, right and finished. (a) classes FITS / MIXED / NOT = thinking closed by 16,384 in both / one / none of the original's runs (picked by success: told, not used for fault); (b) items closed in the original's run i, read on run j, both ways, averaged within the item first. The original gets no end rule (texts that end inside the thinking stay as they are: counted)"""
import sys,os,json,subprocess,numpy as np
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));od=A+'E-0194/b/results';TE=248069
if sys.argv[1]=='grade':
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16')
    for i,n in((1,'REF'),(2,'REF2')):
        W={'math':[],'zebra':[]};e=0
        for r in map(json.loads,open(A+f'E-0194/b/ref82_{i}.jsonl')): m=r['meta'];g=r['gen'];e+=r['stopped'] and TE not in g;W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=n,seed=r['seed'],id=r['group'],idx=m['idx'],gold=m['gold'],gen_ids=g,hit_cap=not r['stopped'],prompt_len=0,n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))
        assert sum(map(len,W.values()))==634
        for t,w in W.items():
            f=f'{od}/rows_{n}_{t}.jsonl';open(f,'w').writelines(json.dumps(x)+'\n' for x in w);subprocess.run([sys.executable,A+'E-0169/p3/score169.py',f,'--task',t,'--out',f'{od}/pu_{n}_{t}.jsonl'],check=True,stdout=subprocess.DEVNULL)
        print(n,'graded, ended inside the thinking',e)
    sys.exit()
rg=np.random.default_rng(0)
def load(n):
    o={}
    for s in('','_e35'):
        for t in('math','zebra'):
            p,w=f'{od}/pu_{n}_{t}{s}.jsonl',f'{od}/rows_{n}_{t}{s}.jsonl'
            if not os.path.exists(p): continue
            c={r['id']:(r['gen_ids'].index(TE)+1 if TE in r['gen_ids'] else 10**6) for r in map(json.loads,open(w))}
            for u in map(json.loads,open(p)): o[t,u['id']]=(c[u['id']],10**6 if u['hit_cap'] else u['n_gen'],u['value']>0)
    assert len(o)==634,(n,len(o));return o
P={a:[load(x) for x in ns] for a,ns in dict(original=('REF','REF2'),HC=('HC','HC2'),A2F=('A2F','A2F2'),A2P=('A2P','A2P2'),A2u=('A2u','A2u2')).items()};I0=sorted(P['HC'][0]);assert all(set(g)==set(I0) for z in P.values() for g in z)
ev=lambda g,k,T:np.array([100.*(g[k][0]<=T),100.*(g[k][1]<=T),100.*(g[k][1]<=T and g[k][2])]);O=P['original']
def c(d): j=rg.integers(0,len(d),(5000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t;f3=lambda x:'%.1f / %.1f / %.1f'%tuple(x)
print('events: thinking closed / answer finished / right and finished')
for t in('math','zebra'):
    I=[k for k in I0 if k[0]==t];n={k:(O[0][k][0]<=16384)+(O[1][k][0]<=16384) for k in I}
    for T in(8192,16384):
        for nm,v in(('FITS',2),('MIXED',1),('NOT',0),('all',None)):
            K=[k for k in I if v is None or n[k]==v]
            if K: print('(a)',t,'by',T,nm,len(K),' | '.join(f'{a} {f3(np.mean([[ev(g,k,T) for k in K] for g in z],(0,1)))}' for a,z in P.items()))
        prs={k:[1-i for i in(0,1) if O[i][k][0]<=16384] for k in I};K=[k for k in I if prs[k]];M={a:np.array([np.mean([ev(z[j],k,T) for j in prs[k]],0) for k in K]) for a,z in P.items()}
        print('(b)',t,'by',T,'closed in one run of the original, read on the other:',len(K));[print('     %-9s'%a,f3(m.mean(0)),'' if a=='original' else '| minus original, closed %s finished %s right %s'%tuple(q(c(m[:,i]-M['original'][:,i])) for i in range(3))) for a,m in M.items()]
