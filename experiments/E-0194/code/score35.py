"""score35.py: step 35. Every arm whose score29.py files and e35_ARM.jsonl exist: texts that had ended inside the thinking are replaced by their continuation after </think> (all arms alike), graded by score169.py on that; the rest unchanged. Paired by item with EE and among arms; item bootstrap 10,000. Arms on 634 items together, arms on the 288 items of step 32 together"""
import os,sys,json,subprocess,numpy as np
B='/SSD/actquant_rloop';od=f'{B}/E-0194/b/results';S169=f'{B}/E-0169/p3/score169.py';J=lambda f:map(json.loads,open(f));T=None;PR=[]
SRC={'EE':f'{B}/E-0187/results','DBR':None,'RSR':f'{B}/E-0190/results/s2'};import re;SRC['DBR']=f'{B}/'+re.search(r"'DBR':f'\{B\}/([^']+)'",open(f'{B}/work/rloop/experiments/E-0194/code/scoreb194.py').read())[1]
A=['EE','DBR','RSR','D22','HC','C9u','D9u','HPT','HET','DB7u','DB7v','F0','F1','F1u','DBX','HC2','RSR2','DBX2','F3','F3m','F3p','F3u','A2u','ET','PT','K2'];ok={}
for a in A:
    d=SRC.get(a,od)
    if not all(os.path.exists(f'{d}/pu_{a}_{t}.jsonl') for t in('math','zebra')): continue
    e=f'{B}/E-0194/b/e35_{a}.jsonl';sp=f'{B}/E-0191/specs/e35_{a}.json';W={}
    if os.path.exists(f'{d}/rows_{a}_math.jsonl'): W={w['id']:w for t in('math','zebra') for w in J(f'{d}/rows_{a}_{t}.jsonl')}
    bad=[k for k,w in W.items() if not w['hit_cap'] and '</think>' not in w['text']]
    if bad and not os.path.exists(e+'.info.json'): print(a,'waits for its continuation:',len(bad));continue
    ok[a]=(d,W,bad)
    if bad:
        if T is None: from transformers import AutoTokenizer;T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16')
        R={r['group']:r for r in J(e)};assert set(R)==set(bad),(a,len(R),len(bad))
        for t in('math','zebra'):
            I=[k for k in bad if W[k]['task']==t]
            if not I: continue
            f=f'{od}/rows_{a}_{t}_e35.jsonl'
            with open(f,'w') as h:
                for k in I:
                    r=R[k];g=r['gen'];w=W[k];n=len(w['gen_ids']);assert g[:n-1]==w['gen_ids'][:-1] and g[n-1]==248069,(a,k);h.write(json.dumps(dict(w,gen_ids=g,hit_cap=not r['stopped'],n_tokens=len(g),n_gen=len(g),text=T.decode(g,skip_special_tokens=False)))+'\n')
            PR.append(subprocess.Popen([sys.executable,S169,f,'--task',t,'--out',f'{od}/pu_{a}_{t}_e35.jsonl'],stdout=subprocess.DEVNULL))
assert all(p.wait()==0 for p in PR);V={};N=('right','cut','tokens')
for a,(d,W,bad) in ok.items():
    U={u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap']),min(u['n_gen'],16384),t) for t in('math','zebra') for u in J(f'{d}/pu_{a}_{t}.jsonl')};old=np.mean([U[k][0] for k in bad]) if bad else 0
    for t in('math','zebra'):
        if any(W[k]['task']==t for k in bad): U.update({u['id']:(100.*(u['value']>0),100.*bool(u['hit_cap']),min(u['n_gen'],16384),t) for u in J(f'{od}/pu_{a}_{t}_e35.jsonl')})
    V[a]=U;print(a,'items',len(U),'continued',len(bad),'right before %.0f %% after %.0f %%'%(old,np.mean([U[k][0] for k in bad]) if bad else 0))
rg=np.random.default_rng(0)
for G,P in((['EE','DBR','RSR','D22','HC','C9u','D9u','HPT','HET','DB7u','DB7v','F0','F1','F1u','DBX','HC2','RSR2','DBX2','F3','F3m','F3p','F3u'],[('DB7u','HC'),('DB7v','HC'),('DBX','HC'),('DBX','DB7v'),('DBX','D22'),('DBX','RSR'),('HC2','RSR2'),('HC2','HC'),('RSR2','RSR'),('DBX2','HC2'),('DBX2','DBX'),('DB7v','DB7u'),('DB7u','DBR'),('F0','RSR'),('F0','DBR'),('F0','HC'),('F3','RSR'),('F3','F1'),('F3','F3p'),('F3m','RSR'),('F3m','F1'),('F3p','F1'),('F1','RSR'),('F1','DBR'),('F1u','HC'),('F1u','DB7u'),('HC','RSR'),('D22','DBR'),('C9u','RSR'),('C9u','HC'),('C9u','D9u'),('HPT','HC'),('HET','HC'),('HET','HPT'),('HET','EE'),('HPT','EE'),('HC','EE')]),(['EE','ET','PT','K2'],[('ET','EE'),('PT','EE'),('ET','PT'),('K2','EE'),('K2','PT')])):
    G=[a for a in G if a in V];K=set.intersection(*[set(V[a]) for a in G])
    for t in('all','math','zebra'):
        I=sorted(k for k in K if t in('all',V['EE'][k][3]));j=rg.integers(0,len(I),(10000,len(I)));z={a:np.array([V[a][k][:3] for k in I]) for a in G};print('##',t,len(I),{a:dict(zip(N,z[a].mean(0).round(1).tolist())) for a in G})
        for a,b in P:
            if a in z and b in z: d=z[a]-z[b];print('  ',a,'-',b,{n:'%+.1f [%.1f, %.1f]'%(d[:,i].mean(),*np.percentile(d[j][:,:,i].mean(1),[2.5,97.5])) for i,n in enumerate(N)})
T2=[(a,b) for a,b in((('HC','HC2'),('RSR','RSR2')),(('DBX','DBX2'),('HC','HC2')),(('DBX','DBX2'),('RSR','RSR2'))) if all(x in V for x in a+b)]
for t in('all','math','zebra'):
    for a,b in T2:
        K=[k for k in sorted(set.intersection(*[set(V[x]) for x in a+b])) if t in('all',V['EE'][k][3])];d=np.array([[np.mean([V[x][k][i] for x in a])-np.mean([V[x][k][i] for x in b]) for i in range(3)] for k in K]);j=rg.integers(0,len(K),(10000,len(K)));print('TWO SEEDS',t,len(K),a[0],'%.1f'%np.mean([V[x][k][0] for x in a for k in K]),b[0],'%.1f'%np.mean([V[x][k][0] for x in b for k in K]),{n:'%+.1f [%.1f, %.1f]'%(d[:,i].mean(),*np.percentile(d[j][:,:,i].mean(1),[2.5,97.5])) for i,n in enumerate(N)})
