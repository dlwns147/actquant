"""score62.py: steps 62 + 62b, ONCE, when everything is there. 546 never-used puzzles + 200 never-used maths: SW (switch), HX (HX1017 as deployed), HC (+ compensation), one seed, end rule for all (final194.grade). Frozen reading: EQUAL to HX1017 if the pooled lower bound of SW - HX is above -2 and the maths point is not below -3"""
import numpy as np
from final194 import *
K=[f'{i:02d}' for i in range(7)]+[f'm{i}' for i in range(4)]
for a in('HX','HC'): grade('fz'+a,[f'bfz_{a}_{k}' for k in K],[f'bfzE_{a}'] if os.path.exists(f'{B}/E-0191/specs/bfzE_{a}.json') else [],True,746)
grade('fzSW',[f'bfz_F1u_{k}' for k in K],[f'ansW_bfz_F1u_{k}' for k in K],False,746)
V={a:get('fz'+a) for a in('SW','HX','HC')};rg=np.random.default_rng(0);ci={};assert all(len(v)==746 for v in V.values())
for t in('all','math','zebra'):
    I=[k for k in sorted(V['SW']) if t in('all',V['SW'][k][3])];j=rg.integers(0,len(I),(10000,len(I)));M={a:np.array([V[a][k][:3] for k in I]) for a in V};print('##',t,len(I))
    for a in V: print('   %-3s right %.1f cut %.1f finished wrong %.1f'%(a,*M[a].mean(0)))
    for a,b in(('SW','HX'),('SW','HC'),('HC','HX')):
        d=M[a]-M[b];q=lambda i:'%+.2f [%.2f, %.2f]'%(d[:,i].mean(),*np.percentile(d[j,i].mean(1),(2.5,97.5)));print('   ',a,'-',b,'right',q(0),'cut',q(1),'finished wrong',q(2));ci[t,a,b]=(d[:,0].mean(),np.percentile(d[j,0].mean(1),2.5))
print('FROZEN: SW EQUALS HX1017 on never-used items:',bool(ci['all','SW','HX'][1]>-2 and ci['math','SW','HX'][0]>=-3))
