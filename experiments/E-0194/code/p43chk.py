"""p43chk.py (host): partner p43's split of the deadline gaps: by which arm still thought at 7,392; unforced failures: is the solution table itself right (len91.py)"""
import sys,os
s_=open(os.path.dirname(os.path.abspath(__file__))+'/score91d.py').read();sys.argv=['x','read'];exec(s_[:s_.index("for nm,I in(('all'")])
fo=lambda n,k:k[0]+'|'+k[1] in F[n]
for x,y in(('H0c','D0c'),('EE','D0c'),('EE','D0r'),('H0r','D0r'),('RSR','DBR'),('H0c','HC')):
    v={n:dict(zip(I0,V((n,),I0,force=True))) if not isinstance(n,tuple) else 0 for n in(x,y)}
    print('##',x,'-',y,'gap in items',sum((v[x][k]>0)*1-(v[y][k]>0) for k in I0))
    for nm,f in(('both forced',(1,1)),('neither',(0,0)),('only '+y,(0,1)),('only '+x,(1,0))):
        I=[k for k in I0 if (fo(x,k),fo(y,k))==f];z=[k for k in I if k[0]=='zebra'];print('  %-12s n %3d (maths %d) right %s %d, %s %d'%(nm,len(I),len(I)-len(z),y,sum(v[y][k]>0 for k in I),x,sum(v[x][k]>0 for k in I)),end='')
        if f==(0,0):
            for n in(x,y):
                w=[k for k in z if v[n][k]<=0];print(' |',n,'puzzle losses',len(w),'table right',sum(ln(n,k)>0 for k in w),'no table read',sum(TAB[n,k][0] in(None,False) and '"solution"' not in '' for k in w)-0,end='')
        print()
C=A+'E-0191/out/coef/' if A.endswith('/') else 0
d,h_=(dict(np.load(C+n+'_lin.npz')) for n in('D0c','H0c'));m=np.minimum(np.load(C+'RES16.npz')['mem'],16384);L=lambda z:1-np.exp(np.minimum(z['a'],0)*m);k=L(d)-L(h_)>.5;f=L(h_)-L(d)>.5
print('compensated laws: kept by HX',k.sum(),'let go',f.sum());[print(x,'|diff| all heads median %.3f p90 %.3f max %.3f; kept set max %.3f'%(*np.percentile(abs(d[x]-h_[x]),(50,90,100)),abs(d[x]-h_[x])[k].max())) for x in'bc']
