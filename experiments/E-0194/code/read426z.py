"""read426z.py (host; step 426 z; the reading stands in mk426z.py, written before output): nothing lowered (Oz) - method (Og), right at the common deadline, 16K items kept, 8K, and both lengths equal weight, items resampled inside length. Checks: forced text kept, replayed log q = the original run's"""
import json,numpy as np,mkfa320 as F
S={}
for f in('score_426.json','score_426v.json','score_426z.json'): S[f]={q['id']:q['value']>0 for q in json.load(open(F.B+f))}
for s in '01':
    n=f'q179v50Oz{s}';R={r['rid']:r for r in json.load(open(F.SP+n+'f.json'))['rows']};P={q['rid']:q for q in F.lines(F.B+n+'.jsonl')};e=[]
    for q in F.lines(F.B+n+'f.jsonl'):
        r=R[q['rid']];assert q['gen'][:r['t_b']]==r['hist'];k=r['meta']['fa']-1;e.append(np.abs(np.array([v[0] for v in q['st'][:k]])-np.array([v[0] for v in P[q['rid'][:-5]]['st'][:k]])))
    e=np.concatenate(e);print(n,'replay within .05 nat %.2f %% of %d'%(100*np.mean(e<.05),len(e)))
g=np.random.default_rng(426);m=lambda d,x,i:(d['|'.join([x,'0',*i])]+d['|'.join([x,'1',*i])])/2
I8=sorted({tuple(k.split('|',2)[2].rsplit('|',1)) for k in S['score_426.json']});I16=sorted({tuple(k.split('|',2)[2].rsplit('|',1)) for k in S['score_426z.json']})
D=[100*np.array([m(S['score_426.json'],'Oz',i)-m(S['score_426.json'],'Og',i) for i in I8]),100*np.array([m(S['score_426z.json'],'Oz',i)-m(S['score_426v.json'],'Og',i) for i in I16])]
B=[d[g.integers(0,len(d),(10000,len(d)))].mean(1) for d in D]
def say(t,p,b): c=np.percentile(b,(2.5,97.5));print(f'{t}: {p:+.1f} [{c[0]:.1f}, {c[1]:.1f}]');return p,*c
say(f'8K ({len(I8)} items)',D[0].mean(),B[0]);say(f'16K ({len(I16)} items)',D[1].mean(),B[1]);p,l,h=say('POOLED',(D[0].mean()+D[1].mean())/2,(B[0]+B[1])/2)
print('VERDICT','NO CONTENT LEFT (upper end under 3)' if h<3 else 'LATE CONTENT LOSS' if p>=3 and l>0 else 'OPEN')
