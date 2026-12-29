"""back287.py (host): do the direct row prices, times c for the state (c = 1, and 2 = step 286's common factor), reproduce the measured result of step 285's OLD queue (K / X 1.40 1.79 2.06 2.34) and its course? Floor .7 m nats a token added to both"""
import io,contextlib,json,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import read287 as R
Q=R.Q;S=Q.S;OLD=Q.D.copy();r=R.pr(0);NEW=np.stack([Q.st[:,[2,3,4,6,8].index(b)]+r[Q.ROWS.index(q)] for b,q in zip(Q.WB,Q.RR)],1)
ME={('N4',.5):(30.1,41.7),('N4',.6):(15.7,27.9),('N8',.5):(19.1,32.7),('N8',.6):(7.2,15.2)}
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';I=json.load(open('../info285.json'));V={}
for k in range(1,9):
    z=np.load(D+f'{k}.jsonl.sx.npz')
    for n in z.files:
        if '_285' in n: q,a=n[:-2].split('_285');V.setdefault(a,{})[q]=z[n][:,2].astype(float)
p=300;F=.7e-3
for (cl,c),(mx,mk) in ME.items():
    M=S.cap(c,cl,p);T=S.LIM[cl];Q.D=OLD;EX,eX=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);EK,eK,_=Q.solve(M,p,T,D=OLD);s=min(EX[0][0],EK[0][0])-p
    Ls=[min(a for a in (I[f'{q}_285X{cl}_{int(100*c)}#1'][0],T)) for q in V['R']] if 'R' in V else [min(I[k][0],T) for k in I if k.endswith(f'_285X{cl}_{int(100*c)}#1')]
    Q.D=NEW;a,_=Q.rates(EX,p,T);b,_=Q.rates(EK,p,T);o=[]
    for f in(1,2):
        x=np.mean([(f*a[0,s:e]+a[1,s:e]+F).sum() for e in Ls]);y=np.mean([(f*b[0,s:e]+b[1,s:e]+F).sum() for e in Ls]);o.append(f'state x {f}: X {x:.1f} K {y:.1f} ratio {y/x:.2f}')
    print(cl,c,'measured X %.1f K %.1f ratio %.2f |'%(mx,mk,mk/mx),' | '.join(o))
    if c==.5 and cl=='N4':
        for nm,E,d in(('X',EX,a),('K',EK,b)):
            t=f'{nm}{cl}_50';f=E[0][0]-p;print('  ',nm,'by 512, measured | forecast state x 1 + KV | state x 2 + KV:',' ; '.join('%.1f | %.1f | %.1f'%(1e3*np.mean([V[t][q][I[f"{q}_285{t}#1"][1]+u:][:512].mean() for q in V[t]]),1e3*(d[0]+d[1]+F)[f+u:f+u+512].mean(),1e3*(2*d[0]+d[1]+F)[f+u:f+u+512].mean()) for u in range(0,3072,512)))
