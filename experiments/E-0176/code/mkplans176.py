import torch,os,shutil
X='/SSD/actquant_rloop'; D=f'{X}/E-0176/plans'; os.makedirs(D,exist_ok=True)
shutil.copy(f'{X}/E-0172/plans/DB7.pt',f'{D}/DB7.pt')
d=torch.load(f'{D}/DB7.pt',map_location='cpu',weights_only=False)
P=d['plan']
for l in list(P):
    b,w=P[l]; P[l]=(torch.full_like(b,32),w)
torch.save(d,f'{D}/F32.pt'); e=torch.load(f'{D}/F32.pt',weights_only=False); print([k for k in e], set(e['plan'][0][0].tolist()), {k:e[k] for k in e if k!='plan'})
import hashlib; print({f:hashlib.sha256(open(f'{D}/{f}','rb').read()).hexdigest()[:16] for f in os.listdir(D)})
