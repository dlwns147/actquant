"""split92.py (host): p43's split of the deadline gaps of the parts of step 92 / 95 by who had to be forced, and right on the items forced in every arm"""
import sys,os
s_=open(os.path.dirname(os.path.abspath(__file__))+'/score91d.py').read();sys.argv=['x','read'];exec(s_[:s_.index("for nm,I in(('all'")])
fo=lambda n,k:k[0]+'|'+k[1] in F[n];v={n:dict(zip(I0,V((n,),I0,force=True))) for n in N}
def sh(x,y):
    print(x,'-',y,'items %+d'%sum((v[x][k]>0)*1-(v[y][k]>0) for k in I0),'|',' | '.join('%s n %d: %s %d %s %d'%(m,len(I),y,sum(v[y][k]>0 for k in I),x,sum(v[x][k]>0 for k in I)) for m,I in((m,[k for k in I0 if (fo(x,k),fo(y,k))==w]) for m,w in(('neither',(0,0)),('both',(1,1)),('only '+y,(0,1)),('only '+x,(1,0))))))
for x in('Ra','Rb','K56','F16','H0r'):
    if x in v: sh(x,'D0r')
for x in('Rac','Rbc','H0c'):
    if x in v: sh(x,'D0c')
J=[k for k in I0 if all(fo(a,k) for a in('D0c','H0c','Rac','Rbc'))];print('forced in all four compensated arms',len(J),{a:int(sum(v[a][k]>0 for k in J)) for a in('D0c','Rac','Rbc','H0c','EE')},[ (a,q(c(np.array([v[a][k]-v['D0c'][k] for k in J])))) for a in('Rac','Rbc','H0c')])
W=[a for a in('D0r','H0r','Ra','Rb','K56','F16','EE') if a in v];J=[k for k in I0 if all(fo(a,k) for a in W)];print('forced in every arm',len(J),{a:sum(v[a][k]>0 for k in J) for a in W})
for a in W:
    if a not in('D0r','EE'): print('  ',a,'- D0r',q(c(np.array([v[a][k]-v['D0r'][k] for k in J]))))
for a in W:
    if a!='EE': J2=[k for k in I0 if fo(a,k) and fo('EE',k)];print('   forced in',a,'and EE',len(J2),'EE -',a,q(c(np.array([v['EE'][k]-v[a][k] for k in J2]))))
