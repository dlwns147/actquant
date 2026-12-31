"""d371.py (step 371): the switch 'plain codec' of arm O plain = the state codec of the PM-KVQ rivals N, A, H, I (joint166.py step_near: nearest level, FP8 queue of 8 writes) in the engine of arm O. Needs E371_PLAIN=1 and E190_LAM=0 (k371.sh). Nothing on disk is edited
 on(state183)  engine (go371.py), before the first launch: kernels() + torch2()
 kernels()     every launch of kern183.py gets DM = 0 and lam = 0, whatever its caller says. No new kernel text:
                 DM = 0   the 2-bit branch 'not DM' of _b1 / _b2: decode rf c z, level where(y >= 0, 1, -1) * where(|y| >= 2, 3, 1) at y = x / rf / c = gdn98x._codes_c, the rivals' own rule, ties too (arm B's kern211.py sent y = -2 to -1; here it goes to -3 as in N, A, H, I). 3, 4, 6, 8 bit never had a dither
                 lam = 0  read-shaped rounding takes a code only where 0 + max(D, 0) + 0 < 0: never. The pass still runs and still counts, so '[br190] rsr: .. codes changed' and st[.., 0] of the lower stores are measured zeros, not a missing pass
 torch2()      dithlib170.dither_quad = 0 for every torch decode (sw194.mat, cut346.decode, d170._dec_codes: s clamp(z, +-3) = s z); d170.fit_dither = the plain fit, so a prompt's end (state all 8 bit there) and state159b.convert keep the levels z of ref163.fit_parts as the rivals' prompt ends do
 cuts()        cut346.encode (used by cut365.py) keeps the levels z of fit_parts at 2 bit too
d170.DM stays 1: it only counts the encodes now (TT), and cut365.py, cut346.py, br190.py ask for it
LEFT AGAINST THE RIVALS, no value of the store: (1) scales and codes come from two launches (_k1, _k2) where the rivals have one (_sts): test371.py counts the bytes, 0 expected; (2) the matrix of a head is rounded once more, to nearest, at each of its cuts: that is the allocation; (3) '[br190] error energy' reads 1.000, theirs 0.000 (no pass there)"""
import os,sys
N=dict(launches=0,two_bit=0,dither=0,rsr=0,fits=0,cuts=0,phase=0);KEEP={}
def need():
    import d170,br190 as BN;assert os.environ.get('E371_PLAIN')=='1' and d170.DM==1 and BN.LAM==0,('arm O plain needs E371_PLAIN=1, E190_LAM=0: start it through k371.sh',os.environ.get('E371_PLAIN'),BN.LAM)
def kernels(Z):
    Q=Z.Q;old=KEEP.setdefault('launches',Q.launches)
    def launches(L,d,inp,o,S,Y,mode,at,ks,tt,ly,co,cs,kap,tau,ut,st,lam,dm,*a,**k):
        r=old(L,d,inp,o,S,Y,mode,at,ks,tt,ly,co,cs,kap,tau,ut,st,0.,0,*a,**k)
        for f,_,x,c in r: N['launches']+=1;N['two_bit']+=c['BC']==2;N['dither']+=c['DM']!=0;N['rsr']+=f is Q._k2 and x[-2]!=0      # x[-2] = LAM of _k2; the graph replays what python launched
        return r
    Q.launches=launches
def torch2():
    import dithlib170 as D,d170,torch
    def quad(t,psi): N['phase']+=1;return torch.zeros(torch.broadcast_shapes(getattr(t,'shape',()),psi.shape),device=psi.device)
    def fit(x,bits,w,layer,t,seed,base_fit,group=32,u=None): N['fits']+=1;return base_fit(x,bits,w,group,u)
    KEEP.update(quad=D.dither_quad,fit=d170.fit_dither);D.dither_quad,d170.fit_dither=quad,fit;assert not bool(d170.dither_d(5,D.keys(0,torch.arange(2),128,128,'cpu'),0).any())
def cuts():
    import inspect,cut346 as C6;s=inspect.getsource(KEEP.setdefault('encode',C6.encode));a="z=D.enc_mode(d170.DM,x,rf*cc[:,None,:],dith(l,h,ph))[0];";assert s.count(a)==1,'cut346.encode has changed';n={};exec(s.replace(a,''),C6.__dict__,n)
    def encode(*q): N['cuts']+=1;return n['encode'](*q)
    C6.encode=encode
def hook(g):
    """hook365.on, then the encode of the cuts (refill371o.py puts it at the end of the engine's build)"""
    import hook365;hook365.on(g);cuts();print('[d371] cuts of a step together: nearest level at 2 bit',flush=True)
def off(Z):
    """the test only"""
    import dithlib170 as D,d170;Z.Q.launches=KEEP.pop('launches');D.dither_quad,d170.fit_dither=KEEP.pop('quad'),KEEP.pop('fit')
def seen(g):
    """at the start of the driver's finish(): what the kernels counted in the lower stores (the 8-bit one: br190's line); a failure goes to J.bad and fails the run"""
    import torch;X,W,BN=g['S158'].X,g['V2'].W,g['BN'];s=[float(sum(t[...,0].double().sum() for t in q)) for q in(BN.S.st,W.st,*(m.st for m in X.M))];b=[float(sum(t[...,2].double().sum() for t in q)) for q in(W.cs.values(),*(m.cs.values() for m in X.M))];Z=sys.modules['state183']
    ok=not any(s) and not any(b) and all(float((x[...,0]).sum())==0 for x in BN.S.done.values()) and N['launches']>0 and N['two_bit']>0 and N['dither']==N['rsr']==0 and N['fits']+N['cuts']>0 and Z.N['old']==0 and Z.Q.launches is not KEEP['launches']
    print(f"[d371] end: launches {N['launches']}, at 2 bit {N['two_bit']}, with a dither {N['dither']}, with read-shaped rounding {N['rsr']}, by other kernels {Z.N['old']}; codes changed by read-shaped rounding, stores 8 bit, A2, {X.wid}: {s}, by the correction {b}; encodes in torch or by fit_parts {N['fits']}, at cuts together {N['cuts']}; plain codec: {ok}",flush=True);ok or g['J'].bad.append(('not the plain codec',dict(N),s,b))
def on(Z): need();kernels(Z);torch2();print('[d371] arm O plain: nearest level at every width, no dither at 2 bit, read-shaped rounding off (lam 0), in writes, cuts and prompt ends',flush=True)
