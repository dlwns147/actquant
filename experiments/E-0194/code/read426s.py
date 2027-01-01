"""read426s.py (host, light): the frozen readings of step 426 at 16K (read426v.py: GO / PARKED; mk426z.py: nothing lowered - method) from the SMALL files only (rows_426*.jsonl answers, score_426*.json grades), as read426v.py right was killed for memory. Same resampling idea (items inside length, 10,000, 95 %); the 8K numbers must come out as in read426b.txt. Replay checks of Og, Op: read426v.txt; of Oz: partner p210 and the run's own verify line"""
import json,re,numpy as np,collections
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/'
a=open('agree244.py').read();i=a.index('def box');ns={};exec('import json,re\n'+a[i:a.index('\nN={}',i)],ns)
S={k:{q['id']:q['value']>0 for q in json.load(open(B+f'score_426{k}.json'))} for k in('','v','z')}
A={k:{} for k in('','v')}
for k in A:
    for l in open(B+f'rows_426{k}.jsonl'): q=json.loads(l);A[k][q['id']]=(ns['box'] if q['task']=='math' else ns['grid'])(q['text'].split('</think>\n\n',1)[1])
it=lambda d,x:sorted({tuple(j.split('|',2)[2].rsplit('|',1)) for j in d if j.startswith(x+'|')})
ag=lambda d,x,i:100.*(d['|'.join([x,'0',*i])] is not None and d['|'.join([x,'0',*i])]==d['|'.join([x,'1',*i])]);ri=lambda d,x,i:50.*(d['|'.join([x,'0',*i])]+d['|'.join([x,'1',*i])])
g=np.random.default_rng(426)
def bo(D): return [d[g.integers(0,len(d),(10000,len(d)))].mean(1) for d in D]
def say(n,D):
    b=bo(D)
    for t,d,x in zip(('8K','16K','pooled'),[*D,None],[*b,sum(b)/2]): p=sum(e.mean() for e in D)/2 if d is None else d.mean();c=np.percentile(x,(2.5,97.5));print(f'{n} {t}: {p:+.2f} [{c[0]:.1f}, {c[1]:.1f}]')
    return p,*c
I=it(S[''],'Og');J=it(S['v'],'Og');Z=it(S['z'],'Oz');print(len(I),len(J),len(Z),'items')
for n,f,d in(('agreement',ag,A),('right',ri,S)): print(n,{(x,k or 'u'):round(np.mean([f(d[k],x,i) for i in(J if k else I)]),1) for k in('','v') for x in('Og','Op')})
r=[say('Og - Op '+n,[np.array([f(d[k],'Og',i)-f(d[k],'Op',i) for i in K]) for k,K in(('',I),('v',J))]) for n,f,d in(('agreement',ag,A),('right',ri,S))]
print('VERDICT Og - Op','GO' if all(x[1]>0 for x in r) else 'PARKED')
print('right on the 100 kept: Oz %.1f Og %.1f'%(np.mean([ri(S['z'],'Oz',i) for i in Z]),np.mean([ri(S['v'],'Og',i) for i in Z])))
p,l,h=say('Oz - Og right',[np.array([ri(S[''],'Oz',i)-ri(S[''],'Og',i) for i in I]),np.array([ri(S['z'],'Oz',i)-ri(S['v'],'Og',i) for i in Z])])
print('VERDICT Oz','NO CONTENT LEFT' if h<3 else 'LATE CONTENT LOSS' if p>=3 and l>0 else 'OPEN')
