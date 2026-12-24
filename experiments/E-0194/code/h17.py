"""h17.py: the 17 heads of layers 16-23 that HX1017 holds wider than DB7 -> E-0194/h17.json. Container"""
import torch,json,numpy as np
R='/SSD/actquant_rloop/';w=lambda f:(lambda p:np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int))(torch.load(R+f,weights_only=False,map_location='cpu')['plan']);x,d=w('E-0183/plans/HX1017.pt'),w('E-0189/plans/DB7.pt');H=[[int(i)//32,int(i)%32] for i in np.where((np.arange(768)>=512)&(x>d))[0]];json.dump(H,open(R+'E-0194/h17.json','w'));print(len(H),H)
