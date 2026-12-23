import torch,collections
A='/SSD/actquant_rloop/'
for n,f in dict(DB7='E-0189/plans/DB7.pt',HX1017='E-0183/plans/HX1017.pt',W5S='E-0190/plans/W5S.pt').items():
    p=torch.load(A+f,map_location='cpu',weights_only=False); print(n,{k:(type(v).__name__, v if not isinstance(v,(dict,torch.Tensor)) else '') for k,v in p.items()}); k=sorted(p['plan'])[0]; print(k,type(p['plan'][k]),[ (type(x).__name__, getattr(x,'shape',len(x) if hasattr(x,'__len__') else x)) for x in p['plan'][k]],[str(x)[:120] for x in p['plan'][k]]); print(collections.Counter(int(x) for k in p['plan'] for x in p['plan'][k][0]))
