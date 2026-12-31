"""read335.py (host): step 335, rules frozen in mk335.py; written before output"""
import json,sys,numpy as np
s=open('readan328.py').read();sys.argv=['x','P4'];exec(s[:s.index("gs=json.load(")]);rng=np.random.default_rng(0)
r0=json.load(open(D+'E-0194/b/gate322_h1r7.score.json'));U={q['rid']:q for q in ld('E-0194/b/gate322_h1r7.jsonl')};A=[q for z in(1,2,3) for q in ld(f'E-0194/b/gate335_h1r7_{z}.jsonl')];cut=lambda k,q:(q['gen'][:MX[tk(k)]],bool(q['stopped'] and len(q['gen'])<=MX[tk(k)]),'')
Y={0:{k:float(r0[k]>0 and cut(k,U[k])[1]) for k in IT}};LN={0:{k:(len(cut(k,U[k])[0]),cut(k,U[k])[1]) for k in IT}}
for z in(1,2,3): O={q['rid'].split('#')[0]:cut(q['rid'],q) for q in A if q['rid'].endswith(f'#{z}')};assert set(O)==set(IT);Y[z]={k:float(v>0) for k,v in grade(f'U{z}',O).items()};LN[z]={k:(len(O[k][0]),O[k][1]) for k in IT}
P={a:json.load(open(D+f'E-0194/b/an328_{a}.score.json')) for a in('P4','P5','P6')}
for t in('zebra','kor'):
    I=[k for k in IT if tk(k)==t];u=np.array([[Y[z][k] for k in I] for z in range(4)]);p={a:np.array([float(P[a][k]>0) for k in I]) for a in P};print('==',t,len(I),'U a seed',(100*u.mean(1)).round(1),'ended',[round(100*np.mean([LN[z][k][1] for k in I]),1) for z in range(4)],'mean %.1f'%(100*u.mean()),{a:round(100*v.mean(),1) for a,v in p.items()})
    fl=[(int((u[a]>u[b]).sum()),int((u[a]<u[b]).sum())) for a in range(4) for b in range(a)];print('flips U against U',fl,'; U against P4',[(int((u[a]>p['P4']).sum()),int((u[a]<p['P4']).sum())) for a in range(4)],'| lengths where both right, median ratio of seeds',[round(float(np.median([LN[a][k][0]/LN[0][k][0] for i,k in enumerate(I) if u[a,i] and u[0,i]])),2) for a in(1,2,3)])
    for a,v in p.items(): d=u.mean(0)-v;b=d[rng.integers(0,len(d),(20000,len(d)))].mean(1);print(f'U (4) - {a} %+.1f [%.1f, %.1f]'%(100*d.mean(),*(100*np.percentile(b,[2.5,97.5]))))
    w=(u.var(0,ddof=1)).mean();n=len(I);print(f'sampling variance of one answer {w:.3f}: seeds a side to see 3 points on these {n} items (two arms, items fixed, 95 % / 80 %): {(2.8/.03)**2*2*w/n:.1f}');r=100*(u.mean()-max(v.mean() for v in p.values()));print('FROZEN',t,'room %.1f'%r,'open' if r>=3 else 'CLOSED')
