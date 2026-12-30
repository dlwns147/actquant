"""mk317c3.py (host): partner p158. Is the cost of the common period ratio (C2) one exceptional head? In C2's two end plans the periods of the pair (720, 721) and of (684, 685) are exchanged; widths and bytes stay -> plansc22.npz (texts 16 to 32, as 317 d)
FROZEN 12-30 23:1x: share of the gap closed = (C2 - C3) / (C2 - P1+), end plans. C3 / P1+ <= 1.02 at N4 .50 -> ONE COMMON RATIO + AN EXCEPTION found on calibration goes forward (then: can the exception be found by whole-state runs?); C3 / P1+ lower end > 1.02 -> head prices stay; else open. N8 .50 told (its gap was 1.6 %)"""
import numpy as np,sched317 as Z,sched179 as S
z=np.load('../plansc21.npz');P=np.load('../plansc18.npz');nm=[str(x) for x in z['names']];N=[];s=[];q=[];k=[];A,B=[720,721],[684,685];iw={w:i for i,w in enumerate(S.W)};ip={p:i for i,p in enumerate(Z.PS)}
by=lambda a,b:sum(int(Z.PB[iw[int(a[2*i])]*4+ip[int(b[2*i])],iw[int(a[2*i+1])]*4+ip[int(b[2*i+1])]]) for i in range(384))
for c in('N4_50','N8_50'):
    i=next(j for j,x in enumerate(nm) if x.startswith(c+' end') and x.endswith(' C2'));w,p=z['s'][i],z['q'][i].copy();j=next(j for j,x in enumerate(P['names'].tolist()) if x.startswith(c+' end') and x.endswith(' P1+'))
    print(nm[i],'bits, periods of 720 721:',w[A],p[A],'684 685:',w[B],p[B],'| P1+ 720 721',P['s'][j][A],P['q'][j][A]);p[A],p[B]=z['q'][i][B],z['q'][i][A];print(' bytes',by(w,z['q'][i]),'->',by(w,p));assert by(w,p)==by(w,z['q'][i]) and (p!=z['q'][i]).any()
    N.append(nm[i][:-2]+'C3');s.append(w);q.append(p);k.append(z['k'][i])
np.savez('../plansc22.npz',names=np.array(N),s=np.array(s).astype(np.int8),k=np.array(k),q=np.array(q),g=np.zeros((len(N),768),int))
