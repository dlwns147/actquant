"""law210.py --spec S --out O (step 210) = brn12_191.py (the law of one write in the engine, by which arm X's constants were fitted, run194m.sh) with the dither at 3 bit: old kernels with d210.old, torch encodes and decodes with d210.torch3, br184q's read of a stored state knows it too. Run by run210l.sh"""
import os,sys,types,d210
X='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[X+'E-0191/code',X+'E-0190/code',X+'E-0190/codeq'];assert os.environ['E170_DM']=='1';d210.old()
P=next(p+'/br184q.py' for p in sys.path if os.path.exists(p+'/br184q.py'));s=open(P).read();a='        if b == 2: out[:, h] += d170._dec_codes(';assert s.count(a)==1,P;m=types.ModuleType('br184q');m.__file__=P;sys.modules['br184q']=m;exec(compile(s.replace(a,a.replace('b == 2','b in (2, 3)')),P,'exec'),m.__dict__)
d210.torch3()
import torch,d170,dithlib170 as D,packed98 as PK;_c=d170._dec_codes;_psi={};_n=[0]
def fast3(L,d,rows,h,tl_,sd_,layer,dither=True):      # the same decode, all rows at once, the phase constant of a head kept; the first 60 calls compared bit for bit
    b,co,ao,nb,na=L.heads[h]
    if b!=3: return _c(L,d,rows,h,tl_,sd_,layer,dither)
    z=PK.unpack_codes(d['codes'][rows,co:co+nb].reshape(len(rows),128,-1),3).float()-3;a=d['aux'][rows,ao:ao+na].float();s=a[:,:128,None]*a[:,None,128:]
    if (layer,h) not in _psi: _psi[layer,h]=D.psi32(D.keys(layer,torch.tensor([h]),128,128,s.device)[0])
    dd=D.dither_quad(torch.tensor([int(t) for t in tl_],device=s.device,dtype=torch.int64)[:,None,None],_psi[layer,h][None]);o=(s*(z-dd).clamp(-3,3),s,z,dd)
    if _n[0]<60: _n[0]+=1;assert all(torch.equal(x,y) for x,y in zip(o,_c(L,d,rows,h,tl_,sd_,layer,dither))),'fast decode differs';_n[0]==60 and print('[law210f] fast decode = the old one in 60 calls',flush=True)
    return o
assert d170.DM==1;d170._dec_codes=fast3;print('[law210] 3-bit dither on: kernels, prefill, stored state',flush=True);f=X+'E-0191/code/brn12_191.py';__file__=f;exec(compile(open(f).read(),f,'exec'),globals())
