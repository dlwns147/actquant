"""score74.py: step 74, frozen reading. (a) tables at 1,024 / 2,048; (b) loss of written tokens on exact-state texts. Host"""
import json,glob,re,numpy as np
from tokenizers import Tokenizer
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');jl=lambda f:map(json.loads,open(f))
s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/score72.py').read();i=s.index('def cells');n_=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());exec(s[i:s.index("if sys.argv")])
def c(d): j=np.random.default_rng(0).integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
F=sorted(glob.glob(A+'E-0191/out/f/t74r_*.jsonl'));N=['F1u','HC','K1','EE']
if len(F)==16:
    V={};bad={};C={}
    for f in F:
        for r in jl(f):
            m=r['meta'];z=cells(r,m['t0']);bad[m['arm'],m['cut']]=bad.get((m['arm'],m['cut']),0)+(z is None);k=(r['group'],m['arm']);v=100.*(bool(z) and all(z))
            V.setdefault(k,{})[m['cut']]=(v,m['closed'],len(m['gold']['rows']))
    I=sorted({k[0] for k in V});assert len(I)==414
    for d in V.values(): d.setdefault(2048,d[1024])
    assert all(set(V[k,n])=={1024,2048} for k in I for n in N);X={m:{n:np.array([V[k,n][m][0] for k in I]) for n in N} for m in(1024,2048)};X['mean']={n:(X[1024][n]+X[2048][n])/2 for n in N};h=np.array([V[k,'HC'][1024][2] for k in I]);print('unreadable',bad)
    for m in X:
        print(m,'in hand',{n:round(X[m][n].mean(),1) for n in N},'closed' if m!='mean' else '',{n:round(100*np.mean([V[k,n][m][1] for k in I]),1) for n in N} if m!='mean' else '','|',' '.join(f'{a}-{b} {q(c(X[m][a]-X[m][b]))}' for a,b in(('HC','F1u'),('K1','F1u'),('EE','F1u'),('HC','EE'),('K1','HC'))))
        print('    by houses',{int(u):{n:round(X[m][n][h==u].mean(),1) for n in N} for u in np.unique(h)})
    g,k=[c(X['mean'][a]-X['mean']['F1u']) for a in('HC','K1')];l=g[0]>=3 and g[1]>0;b=k[0]>=3 and k[1]>0
    print('FROZEN (a):','LATER and CURED BY THE BAND' if l and b else 'LATER' if l else 'CURED BY THE BAND only' if b else 'NEITHER' if max(g[0],k[0])<3 and g[1]<=0 and k[1]<=0 else 'OPEN')
else: print('(a) parts in',len(F))
D=A+'E-0191/out/f/t74_';M=['Fc','C1','C2','K1','Hc','G1','J1']
if all(glob.glob(D+n+'.jsonl') for n in M):
    L={n:{r['group']:-np.array(r['st'],float)[:r['t_b']-1,0].mean()*1000 for r in jl(D+n+'.jsonl')} for n in M};I=sorted(L['Fc']);assert len(I)==137;Y={n:np.array([L[n][k] for k in I]) for n in M}
    R={a:c(Y[a]-Y[b]) for a,b in(('C1','Fc'),('C2','Fc'),('K1','Fc'),('G1','Hc'),('J1','Hc'),('Hc','Fc'))};print('(b) loss per 1,000',{n:round(Y[n].mean(),1) for n in M},'|',' '.join(f'{a} {q(t)}' for a,t in R.items()))
    ok=all(R[a][2]<0 for a in('K1','C1','C2')) and R['K1'][0]<R['C1'][0]<R['C2'][0] and all(abs(R[a][0])<abs(R['C1'][0])/2 for a in('G1','J1'))
    print('FROZEN (b):','PRICE CANDIDATE' if ok else 'NOT' if R['C1'][2]>=0 or R['K1'][2]>=0 else 'OPEN')
