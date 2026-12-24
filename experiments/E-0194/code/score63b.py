"""score63b.py [check]: step 63, second seed: A2u (mean of two) against S3 (one seed) and SW (mean of two, step 61b), and the frozen choice (1)-(3). check: seed 1 graded again by final194.py must give step 61's and step 63's rows"""
import sys,numpy as np
from final194 import *
c8=lambda a:[f'{a}_{k:02d}' for k in range(8)]
if sys.argv[1:]==['check']:
    grade('A2uX',c8('A2u'),['e35_A2u'],True,634);grade('SWX',c8('F1u'),[f'ansW_{k}' for k in range(8)],False,634)
    for a,b in(('A2uX','A2u'),('SWX','SW')):
        x,y=get(a),get(b);print(a,'equals',b,x==y,[k for k in y if x.get(k)!=y[k]][:5]);assert x==y
    sys.exit()
grade('A2u2',c8('A2u2'),['e35_A2u2'] if os.path.exists(f'{B}/E-0191/specs/e35_A2u2.json') else [],True,634);grade('SW2',c8('F1u2'),['ansW_F1u2_%02d'%k for k in range(8)],False,634)
V={a:get(a) for a in('A2u','A2u2','SW','SW2','S3','RSR2','HC','HC2')};V['RSR']=get('RSR',f'{B}/E-0190/results/s2');assert all(len(v)==634 for v in V.values()),{a:len(v) for a,v in V.items()}
P=dict(A2=('A2u','A2u2'),SW=('SW','SW2'),S3=('S3',),HX=('RSR','RSR2'),HC=('HC','HC2'));rg=np.random.default_rng(0);ci={}
for t in('all','math','zebra'):
    K=[k for k in sorted(V['SW']) if t in('all',V['SW'][k][3])];j=rg.integers(0,len(K),(10000,len(K)));M={p:np.mean([[V[a][k][:3] for k in K] for a in A],0) for p,A in P.items()};print('##',t,len(K))
    for a in V: print('   %-5s right %.1f cut %.1f finished wrong %.1f'%(a,*np.mean([V[a][k][:3] for k in K],0)))
    for a,b in(('A2','S3'),('A2','SW'),('SW','A2'),('SW','HX'),('SW','HC'),('A2','HX'),('A2','HC')):
        d=M[a]-M[b];q=lambda i:'%+.2f [%.2f, %.2f]'%(d[:,i].mean(),*np.percentile(d[j,i].mean(1),(2.5,97.5)));print('   ',a,'-',b,'right',q(0),'cut',q(1));ci[t,a,b]=np.percentile(d[j,0].mean(1),(2.5,97.5))
one=ci['all','A2','S3'][0]>-2 and ci['all','A2','SW'][0]>-2;two=ci['all','SW','A2'][0]>0 and ci['all','SW','HX'][0]>-2
print('FROZEN CHOICE:','(1) static A2' if one else '(2) the switch SW' if two else '(3) none');print('step 61b: SW EQUALS HX1017 on two seeds:',ci['all','SW','HX'][0]>-2)
