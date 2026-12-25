"""score91.py grade ARM... (container) | read (host): step 91, frozen readings of plan.md. widths {DB7, HX1017} x law {deployed, compensated} x residual {on, off}, right and complete by 8,192, own answers, end rule for all"""
import sys,os,json,io,contextlib,numpy as np
if sys.argv[1]=='grade':
    from final194 import grade
    A='/SSD/actquant_rloop/'
    for a in sys.argv[2:]: assert a in('D0r','D0c','H0r','H0c');grade(a,[f'{a}_{k:02d}' for k in range(8)],[f'e35_{a}'] if os.path.exists(A+f'E-0191/specs/e35_{a}.json') else [],True,634)
    sys.exit()
h=os.path.dirname(os.path.abspath(__file__));s=open(h+'/len90.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(s.replace('__file__',repr(h+'/len90.py')))
for n in('DB7v','HC','D0r','D0c','H0r','H0c'): P[n]=nat(n)
N=('EE','DBR','DB7v','D0r','D0c','RSR','HC','H0r','H0c');rg=np.random.default_rng(0);K={}
def rat(I,x,y,u,w):
    a=V((x,),I)-V((y,),I);d=V((u,),I)-V((w,),I);j=rg.integers(0,len(I),(5000,len(I)));z=a[j].mean(1)/d[j].mean(1);return a.mean()/d.mean(),*np.percentile(z,(2.5,97.5))
for nm,I in(('all',I0),('original <= 8192',[k for k in I0 if b(k)<=8192]),('original 8192-16384',[k for k in I0 if 8192<b(k)<=16384]),('maths',[k for k in I0 if k[0]=='math']),('puzzles',[k for k in I0 if k[0]=='zebra'])):
    print('##',nm,len(I),' | '.join('%s %.1f'%(n,V((n,),I).mean()) for n in N),'| cut by 8,192:',' '.join('%s %.1f'%(n,100*np.mean([P[n][k][1]>8192 or P[n][k][2] for k in I])) for n in N))
    for x,y in(('D0r','DBR'),('D0c','DB7v'),('D0c','D0r'),('D0r','EE'),('D0c','EE'),('H0r','RSR'),('H0c','HC'),('H0c','H0r'),('H0r','D0r'),('H0c','D0c'),('H0r','EE'),('H0c','EE')): K[nm,x,y]=c(V((x,),I)-V((y,),I));print('   %-4s - %-4s %s'%(x,y,q(K[nm,x,y])))
r=rat(I0,'D0r','DBR','EE','DBR');g=rat(I0,'H0r','D0r','RSR','DBR');t=K['all','D0r','DBR'];print('r = %.2f [%.2f, %.2f]'%r,'g = %.2f [%.2f, %.2f]'%g)
print('FROZEN 1:','RESIDUAL' if r[0]>=2/3 and t[1]>0 else 'MEAN LAW' if r[0]<=1/3 else 'BOTH' if t[1]>0 else 'OPEN','| 2:','LAW' if g[0]>=2/3 else 'RESIDUAL' if g[0]<=1/3 else 'BOTH','| 3:','NOTHING ELSE NEEDED' if K['all','D0c','EE'][1]>-2 else 'OPEN' if K['all','D0c','EE'][2]>=0 else 'SOMETHING ELSE')
