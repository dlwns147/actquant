"""refill207.py (step 207) = refill179w.py (text read at run time, not edited) + the driver joint207.py (arm V: state heads over (bits, K)). Usage, spec, outputs as refill179w.py; run it under go207.py; packed KV store: go207.py refill179kq.py --base refill207.py
A new text in a slot: every head at 8 bit with its starting K (X.k0), queue empty (the slot's stores are cleared as before). The steps a slot's row made go with the row"""
import os
# _m207, not _m: refill179k.py keeps its own __name__ in _m across this text; taken over, its main did not start and the run ended without a word
_r=os.path.dirname(os.path.abspath(__file__));_w=os.path.join(_r,'refill179w.py');_v=open(_w).read()
for _c,_d in(("\"DRV=('joint179','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:2];LOSS=DRV[:4]\"","\"DRV=('joint179','joint207','joint179w','joint179s','joint179f','joint179p','joint179u');TABS=DRV[:3];LOSS=DRV[:5]\""),('"if d in DRV[2:]: R+="','"if d in DRV[3:]: R+="'),
    ("'joint179w','state159b','state179'))\"","'joint179w','state159b','state179','joint207','state207','kern207'))+str(RF.spec.get('k0'))+__import__('hashlib').sha1(b''.join(open(q,'rb').read() for q in ['/SSD/actquant_rloop/E-0191/out/coef/V207_cmp.npz'] if os.path.exists(q))).hexdigest()\"")): assert _v.count(_c)==1,('refill179w.py has changed',_c);_v=_v.replace(_c,_d)
# places in refill162c.py's text, which refill179.py's text reads, which this one's does
_n='exec(compile(_t,_g,\'exec\'),globals())';assert _v.count(_n)==1
_v=_v.replace(_n,'''_m207="exec(compile(_q,_f,'exec'),globals())";assert _t.count(_m207)==1
_t=_t.replace(_m207,"""for _a,_b in((\\"            for h in X.at: h[r]=0\\\\n\\",\\"            for h in X.at: h[r]=0\\\\n            for q,h in enumerate(X.kq): h[r]=torch.tensor(X.k0[32*q:32*q+32],dtype=h.dtype,device=h.device)\\\\n\\"),
    (\\"h.update(arr=X.arr[:,r].copy(),\\",\\"h.update(kp=[v[1:] for v in X.kp if v[0]==r],arr=X.arr[:,r].copy(),\\"),(\\"        if X.crc is not None: h['crc']=\\",\\"        X.kp=[v for v in X.kp if v[0]!=r]\\\\n        if X.crc is not None: h['crc']=\\"),
    (\\"            X.arr=np.stack([h['arr'] for h in H],1);\\",\\"            X.kp=[(i,*v) for i,h in enumerate(H) for v in h['kp']];X.arr=np.stack([h['arr'] for h in H],1);\\")): assert _q.count(_a)==1,(_q.count(_a),_a);_q=_q.replace(_a,_b)
"""+_m207)
'''+_n)
exec(compile(_v,_w,'exec'),globals())
