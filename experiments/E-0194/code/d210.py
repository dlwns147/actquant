"""d210.py (step 210): the switch of the 3-bit dither (kern210.py for the formula). Nothing on disk is edited
 on(state183)  engine of arm T (go210.py): kernels kern210.py; E210_D3=1 also the torch side, =0: arm X
 torch3()      encodes of whole matrices (d170.fit_dither: ls126._write, i.e. every conversion, and a prefill at 3 bit) and decodes (sw194.mat: own_mat and the checks; d170._dec_codes)
 old()         the kernels before step 180 (gdn126s, cmp191k, gdn190r) with the same dither at 3 bit: for the measured law of a write (law210.py) and as second text of the same formula in test210.py. Before anything imports them"""
import os,sys,importlib.util
ON=[0]
def _put(name,text):
    """the text as a file: triton reads a kernel's source by its file"""
    import hashlib,tempfile
    p=os.path.join(tempfile.gettempdir(),f'kern210_{os.getuid()}',hashlib.sha256(text.encode()).hexdigest()[:16],name+'.py')
    if not os.path.exists(p): os.makedirs(os.path.dirname(p),exist_ok=True);t=f'{p}.{os.getpid()}';open(t,'w').write(text);os.replace(t,p)
    return p
def torch3():
    if ON[0]: return
    ON[0]=1;import torch,d170,dithlib170 as D;f0,c0=d170.fit_dither,d170._dec_codes
    def fit3(x,bits,w,layer,t,seed,base_fit,group=32,u=None):
        dec,z,rf,c,i=f0(x,bits,w,layer,t,seed,base_fit,group,u);b3=bits.to(x.device)==3
        if d170.DM!=1 or not bool(b3.any()): return dec,z,rf,c,i
        xf=x.float();s=rf*c;_,H,K,V=xf.shape;d=d170.dither_d(t,D.keys(layer,torch.arange(H),K,V,x.device),seed);z3=torch.round(torch.where(s!=0,xf/s,torch.zeros_like(xf))+d).clamp(-3,3);b3=b3[None,:,None,None]
        return torch.where(b3,s*(z3-d).clamp(-3,3),dec),torch.where(b3,z3,z),rf,c,i
    def codes3(L,d,rows,h,tl_,sd_,layer,dither=True):
        b,co,ao,nb,na=L.heads[h]
        if b!=3: return c0(L,d,rows,h,tl_,sd_,layer,dither)
        import packed98 as P;n=len(rows);z=P.unpack_codes(d['codes'][rows,co:co+nb].reshape(n,128,-1),3).float()-3;a=d['aux'][rows,ao:ao+na].float();s=a[:,:128,None]*a[:,None,128:];k=D.keys(layer,torch.tensor([h]),128,128,s.device)[0];dd=torch.stack([d170.dither_d(int(t),k,0) for t in tl_]);return s*(z-dd).clamp(-3,3),s,z,dd
    d170.fit_dither,d170._dec_codes=fit3,codes3;W=sys.modules.get('sw194')
    if W:
        import inspect;s=inspect.getsource(W.mat);a="if b == 2 else s * (code - (2 ** (b - 1) - 1))";assert s.count(a)==1,'sw194.mat has changed'
        exec(compile(s.replace(a,"if b == 2 else s * (code - 3 - d170.dither_d(t, D.keys(j, hs, K, V, dev), 0)).clamp(-3, 3) if b == 3 else s * (code - (2 ** (b - 1) - 1))"),'d210(sw194.mat)','exec'),W.__dict__)
def on(Z):
    import d170,kern210 as Q;e=os.environ['E210_D3'];assert e in('0','1') and d170.DM==1 and 'sw194' in sys.modules;Q.D3=e=='1';Z.Q=Q
    if Q.D3: torch3()
    print(f'[d210] subtractive dither at 2 bit{" and 3 bit" if Q.D3 else " only (arm X)"}',flush=True)
_K="((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)";_C=lambda e,i:f"{i}{e} = sp * tl.minimum(tl.maximum({'z' if e=='e0' else 'zn'} - dd, -3.0), 3.0) - x\n"
OLD=dict(
 gdn126s=(("            x = (rf[:, None] * ccv[None, :]) * z\n",f"            if BC == 3 and DM:\n                dd = _dith(DM, tp, seedv, {_K})\n                x = (rf[:, None] * ccv[None, :]) * tl.minimum(tl.maximum(z - dd, -3.0), 3.0)\n            else:\n                x = (rf[:, None] * ccv[None, :]) * z\n",1),
  ("    else:\n        z = _codes_c(_div(y0, c[None, :],",f"    elif DM and BC == 3:\n        dd = _dith(DM, te, seedv, {_K})\n        sst = rr * c[None, :]\n        yy = tl.where(sst != 0, tl.div_rn(x, sst), 0.0)\n        z = tl.minimum(tl.maximum(libdevice.rint(yy + dd), -3.0), 3.0)\n    else:\n        z = _codes_c(_div(y0, c[None, :],",1),
  ("DM if BC == 2 else 0, tp","DM if BC < 4 else 0, tp",1),("FD, DX, WP, 1)\n","FD, DX, WP, 1, DM, te, seedv, kbase)\n",1),("FD, DX, WP, RC)\n","FD, DX, WP, RC, DM, te, seedv, kbase)\n",1),
  ("x2 = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP)\n","x2 = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP, DM if BC < 4 else 0, tp, seedv, kbase)\n",1),("DM=(dm if c == 2 else 0)","DM=(dm if c in (2, 3) else 0)",2)),
 cmp191k=(("    else:\n        yy = tl.div_rn(tl.div_rn(xn, rr), c[None, :])\n",f"    elif BC == 3 and DM:\n        dd = _dith(DM, te, 0, {_K})\n        yy = tl.where(sp != 0, tl.div_rn(xn, sp), 0.0)\n        z1 = tl.minimum(tl.maximum(libdevice.rint(yy + dd), -3.0), 3.0)\n        z1 = tl.where(xn == x, z0, z1)\n        d0 = sp * tl.minimum(tl.maximum(z0 - dd, -3.0), 3.0); d1 = sp * tl.minimum(tl.maximum(z1 - dd, -3.0), 3.0)\n    else:\n        yy = tl.div_rn(tl.div_rn(xn, rr), c[None, :])\n",1),("DM=(dm if c == 2 else 0)","DM=(dm if c in (2, 3) else 0)",2)),
 gdn190r=(("        else:\n            e0 = sp * z - x\n","        elif BC == 3 and DM:\n            dd = _dith(DM, te, 0, ((kbase + j) * 128 + cc_).to(tl.uint32))\n"+_C('e0',' '*12)+"        else:\n            e0 = sp * z - x\n",1),("        else:\n            e1 = sp * zn - x\n","        elif BC == 3 and DM:\n"+_C('e1',' '*12)+"        else:\n            e1 = sp * zn - x\n",1),("DM=(dm if c == 2 else 0)","DM=(dm if c in (2, 3) else 0)",1)))
def old():
    assert not set(OLD)&set(sys.modules),'imported before the patch';q='/SSD/actquant_rloop/work/rloop/experiments/E-0190/codeq'
    if q not in sys.path: sys.path.append(q)
    for n,R in OLD.items():
        f=importlib.util.find_spec(n).origin;s=open(f).read()
        for a,b,k in R: assert s.count(a)==k,(f,'has changed',s.count(a),a);s=s.replace(a,b)
        sp=importlib.util.spec_from_file_location(n,_put(n,s));m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);print('[d210]',f,'with the dither at 3 bit',flush=True)
