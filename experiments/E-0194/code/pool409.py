"""pool409.py (host): the three tasks of the set pooled with equal weight a task (mk409.py), maths and puzzles = mean of the 4K, 8K, 16K cells. Right = graded AND ended. Items resampled inside each cell (two draws together). Written 2027-01-01 20:35 after every single cell had been read: the pooled intervals are DESCRIPTIVE, the weights alone were fixed before
method - rival 98.75 %; W4 alone - arm 95 %: LEVEL = upper end < 3"""
import sys,json,numpy as np
sys.argv=['x','none'];src=open('read409.py').read();exec(src[:src.index("if sys.argv[1]=='rows'")])
RS=B+'results/side';R=lambda f:json.load(open(RS+f+'.json'))['rows'];g=np.random.default_rng(0);NAME={'N':'PM-KVQ on 8 bit','A':'on @4','H':'on @5','I':'on @6','Og':'THE METHOD','Oz':'nothing lowered','W4':'W4 alone'}
FORM={('r','60'):dict(N='N',A='F',H='H',I='I'),('u','60'):dict(N='N',A='F',H='E',I='W'),('v','60'):dict(N='T',A='F',H='E',I='W')};IDX={}
KF=dict(N='NT',A='AF',H='HE',I='IW',Og='Og',Oz='Oz',W4='W4')
def kor(c,a):
    s='w4' if a=='W4' else c;S={q['id']:q['value']>0 for q in json.load(open(B+f'kor409_{s}.score.json'))};v=K[s][KF[a]];I=sorted({k[0] for k in v});return 100*np.array([np.mean([v[i,k][2] and S[f'{KF[a]}#{i}#{k}'] for k in(0,1)]) for i in I])
K={s:cell(s) for s in('kp','kq','w4')};ix=g.integers(208,size=(20000,208));bx={}
def arm(cap,a):
    """point and bootstrap of maths, puzzles, KOR"""
    P,Bt={},{}
    for c in 'ruv':
        x=R(f'408_{c}') if a=='W4' else R(f'_q179{c}50Oz') if a=='Oz' else R(f'_q179{c}{cap}'+(FORM.get((c,cap),{}).get(a,a)));z=R(f'_q179{c}50Oz');J=sorted({i[:-2] for i in z});assert set(x)==set(z)
        for t in('math','zebra'):
            j=[q for q in J if z[q+'#1']['task']==t];v=100*np.array([np.mean([x[q+s]['right'] for s in('#1','#2')]) for q in j]);b=bx.setdefault((c,t),g.integers(len(j),size=(20000,len(j))));P.setdefault(t,[]).append(v.mean());Bt.setdefault(t,[]).append(v[b].mean(1))
    k=kor('kp' if cap=='50' else 'kq',a if a!='Oz' else 'Oz') if not(a=='Oz' and cap=='60') else kor('kp','Oz');return np.array([np.mean(P['math']),np.mean(P['zebra']),k.mean()]),np.stack([np.mean(Bt['math'],0),np.mean(Bt['zebra'],0),k[ix].mean(1)],1)
f=lambda d,b,p:'%+.1f [%.1f, %.1f]'%(d,*np.percentile(b,(p,100-p)))
for cap in('50','60'):
    V={a:arm(cap,a) for a in NAME};print('CAP .'+cap);m,mb=V['Og'];w,wb=V['W4']
    for a,(p,b) in V.items(): print(f'  {NAME[a]:16} maths {p[0]:.1f} puzzles {p[1]:.1f} KOR {p[2]:.1f} | mean {p.mean():.1f}'+('' if a=='Og' else ' | method - it '+f(m.mean()-p.mean(),mb.mean(1)-b.mean(1),.625 if a in 'NAHI' else 2.5))+('' if a=='W4' else ' | W4 alone - it '+f(w.mean()-p.mean(),wb.mean(1)-b.mean(1),2.5)+(' LEVEL' if np.percentile(wb.mean(1)-b.mean(1),97.5)<3 else '')))
