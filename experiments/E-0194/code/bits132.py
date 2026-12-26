import torch,numpy as np
A='/SSD/actquant_rloop/';o={}
for n,p in (('E32','E-0194/E32.pt'),('D32e','E-0194/D32e.pt'),('DB7','E-0189/plans/DB7.pt'),('HX','E-0183/plans/HX1017.pt'),('I7','E-0194/I7.pt'),('W32','E-0194/W32.pt'),('D32','E-0194/D32.pt')):
    d=torch.load(A+p,weights_only=False)['plan'];o[n]=np.array([x for q in d.values() for x in q[0].tolist()])
q=np.load(A+'E-0194/q117.npz');print({k:q[k].shape for k in q.files})
for a in o: print(a,'mean bits by 4 layers',[round(float(o[a].reshape(24,32)[i:i+4].mean()),2) for i in range(0,24,4)],'2-bit by 4 layers',[int((o[a].reshape(24,32)[i:i+4]==2).sum()) for i in range(0,24,4)])
for a in o: print(a,'same width as',{b:round(float((o[a]==o[b]).mean()),2) for b in o})
np.savez(A+'E-0194/bits132.npz',**o)
