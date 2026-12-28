"""read215.py: step 215, fork at 6,144 new tokens, 100 maths and 100 puzzle items x 2 continuations of at most 8,192 tokens. FROZEN before any output
E = text ended by itself within the continuation (right or not told beside, once graded); points, item = mean of its two continuations, 20,000 resamples of items within a task
SIGNED        maths E(fS) - E(fR) above 0 with its lower end above 0, AND (maths - puzzles) of that difference with its lower end above 0
NOT SIGNED    maths upper end below +3, or (maths - puzzles) point below 0
else OPEN. fK - fR is the control: a KV cut should not show the same split; told beside. Also: mean new tokens, a text that did not end counted as 8,192
Forecast (mine, 12-28 16:0x): maths fS - fR +6, puzzles -8; fK - fR -2, -4"""
import json,os,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';L0=6144;MORE=8192;A=('fR','fS','fK');g=np.random.default_rng(0);R={}
for a in A:
    for s in '12':
        f=D+f'q179c50V_{a}{s}.jsonl'
        if not os.path.exists(f): sys.exit(f'NOT COMPLETE: {f}')
        q=0
        for l in open(f): x=json.loads(l);R[a,x['rid'].split('_')[0],s]=(bool(x['stopped']),len(x['gen'])-L0,None);q+=1;del x      # rows kept small: the login node killed the first form
        assert q==200,(f,q)
K=sorted({k for _,k,_ in R});T={x['rid'].split('_')[0]:{'math':'maths','zebra':'puzzles'}['math' if x['meta']['task'].startswith('math') else 'zebra'] for x in json.load(open(D[:-9]+'E-0191/specs/q179c50V_fR1.json'))['rows']};assert set(T)==set(K)
print({t:sum(v==t for v in T.values()) for t in('maths','puzzles')},'items; first names',K[:2],K[-2:])
def m(a,k,j): return np.mean([R[a,k,s][0]*100 if j==0 else min(R[a,k,s][1],MORE) if R[a,k,s][0] else MORE for s in '12'])
o={}
for j,n in((0,'ended, %'),(1,'new tokens')):
    for t in('maths','puzzles'):
        J=[k for k in K if T[k]==t];V={a:np.array([m(a,k,j) for k in J]) for a in A};I=g.integers(0,len(J),(20000,len(J)));print(n,t,{a:round(V[a].mean(),1) for a in A})
        for a in('fS','fK'): z=V[a]-V['fR'];b=z[I].mean(1);o[a,t,j]=(z.mean(),b);print(f'   {a} - fR {z.mean():+.1f} [{np.quantile(b,.025):.1f}, {np.quantile(b,.975):.1f}]')
    for a in('fS','fK'): p=o[a,'maths',j][0]-o[a,'puzzles',j][0];b=o[a,'maths',j][1]-o[a,'puzzles',j][1];o[a,'d',j]=(p,b);print(f'   {a}: maths - puzzles {p:+.1f} [{np.quantile(b,.025):.1f}, {np.quantile(b,.975):.1f}]')
p,b=o['fS','maths',0];q,c=o['fS','d',0];lo=lambda b:np.quantile(b,.025)
print('VERDICT:','SIGNED' if p>0 and lo(b)>0 and lo(c)>0 else 'NOT SIGNED' if np.quantile(b,.975)<3 or q<0 else 'OPEN')
