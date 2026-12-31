"""pool372.py (host): post hoc after p182: slips and right lines of step 372 without the text with the largest slip difference; X, O, G against P (Op) pooled over caps .50 and .60 (same 100 texts)"""
import sys,io,contextlib,numpy as np
sys.path.insert(0,'.');src=open('read372.py').read().split('\nZ=(')[0];R={}
for c in '16':
    sys.argv=['x',c];g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'r','exec'),g)
    R[c]=g;r=g['r'];W=g['W'];ci=lambda d,z=(2.5,97.5):f'{d.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(W@d/100,z))
    for b in 'NAHI':
        x,y,e=g['slips']('P',b);d=x-y;k=np.argsort(-abs(d))[:3];print(c,'P -',b,'slips',x.sum(),y.sum(),'largest texts',[(int(i),int(d[i])) for i in k],end=' | ')
        x,y,e=[v.copy() for v in(x,y,e)];i=k[0];x[i]=y[i]=e[i]=0;q=100*(W@(x-y))/(W@e);print('without it %.2f [%.2f, %.2f] (98.75 %%)'%(100*(x-y).sum()/e.sum(),*np.percentile(q,(.625,99.375))),'| right lines without it %+.2f'%np.delete(r('P')-r(b),i).mean(),'texts up/down',int((r('P')>r(b)).sum()),int((r('P')<r(b)).sum()))
for a,b in('XP','OP','XO'):
    d=[R[c]['r'](a)-R[c]['r'](b) for c in '16'];B=[R[c]['both'](a,b) for c in '16'];print(a,'-',b,'.50',ci(d[0]),'.60',ci(d[1]),'mean',ci((d[0]+d[1])/2),'| both wrote mean',ci((B[0]+B[1])/2))
