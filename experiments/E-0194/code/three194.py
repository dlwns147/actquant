"""three194.py: old-content loss of the three fast heads (8,28), (9,18), (0,31) and neighbours in every plan before / after the cure of weak writes, widths, and what separates LUa from LHa"""
import sys,numpy as np,os,torch
H='/SSD/actquant_rloop/work/rloop/experiments/';D='/SSD/actquant_rloop/';src=open(H+'E-0194/code/law194.py').read().replace('/data-store1/leesangjun/SSD/SJ/actquant_rloop/',D);sys.argv=['x'];exec(src)
L=D+'E-0194/law/';O=H+'E-0191/calls/law_out/';V=D+'E-0191/out/rep/vsp_'
f=dict(HX=V+'HX1017.jsonl.gain.npz',HXc=O+'HX1017_u2.jsonl.gain.npz',DB=V+'DB7.jsonl.gain.npz',DBc=O+'DB7_u1.jsonl.gain.npz',W5=V+'W5S.jsonl.gain.npz',W5c=O+'W5S_u2.jsonl.gain.npz',C9=L+'C9.jsonl.gain.npz',C9c=L+'C9u.jsonl.gain.npz',D9=L+'D9.jsonl.gain.npz',D9c=L+'D9u.jsonl.gain.npz')
X={k:law(v)[0] for k,v in f.items() if os.path.exists(v)};P={'HX':'E-0183/plans/HX1017.pt','DB':'E-0189/plans/DB7.pt','W5':'E-0190/plans/W5S.pt','C9':'E-0194/C9.pt','D9':'E-0194/D9.pt'};w={}
for k,v in P.items(): q=torch.load(D+v,weights_only=False,map_location='cpu')['plan'];w[k]=np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int)
for h in [(8,28),(9,18),(0,31),(16,4),(1,10),(5,21)]: print(h,'memory',round(float(mem[h]),2),'| a:',{k:round(float(x[h][0]),3) for k,x in X.items()},'| width',{k:int(v[h]) for k,v in w.items()})
A=lambda n:np.load(C+n+'_lin.npz')['a'];d=A('LUa')-A('LHa');i=np.argsort(-abs(d).ravel())[:8];print('LUa - LHa largest:',[(int(k//32),int(k%32),round(float(A('LHa').ravel()[k]),3),round(float(A('LUa').ravel()[k]),3)) for k in i],'others > .01',int((abs(d)>.01).sum()))
