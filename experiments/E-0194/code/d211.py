"""d211.py (step 211): the switch 'no dither at 2 bit' (arm B). d170.DM stays 1: counters and argument lists are arm X's; the dither value itself is 0. Nothing on disk is edited
 on(state183)  engine (go211.py): E211_ND=1 put() + torch2(); =0 nothing: arm X
 put()         kernels: kern211._dith in every loaded module that holds gdn126s._dith (gdn126s, kern158, kern183, cmp191k, gdn190r, gdn190b ..); refused when a kernel that uses it was hashed before. Triton's cache key holds the source of called functions, so the compiled kernels get their own names
 torch2()      dithlib170.dither_quad = 0: d170.dither_d, so fit_dither (conversions, prefill), _dec_codes, sw194.mat (own_mat and the checks). replay187.quad is left alone: references choose for themselves (ref211.py)"""
import os,sys
def held(): return {n:m for n,m in list(sys.modules.items()) if n!='kern211' and getattr(m,'__dict__',{}).get('_dith') is not None}
def put():
    import gdn126s,kern211;r=[]
    for n,m in held().items():
        if m._dith is kern211._dith: continue
        for f in vars(m).values(): assert '_dith(' not in str(getattr(f,'src','')) or getattr(f,'hash',None) is None,(n,f,'ran before the switch')
        m._dith=kern211._dith;r.append(n)
    assert 'gdn126s' in r or not r;return r
def torch2():
    import dithlib170 as D,d170,torch;D.dither_quad=lambda t,psi:((t*psi)&0).float();assert not bool(d170.dither_d(5,D.keys(0,torch.arange(2),128,128,'cpu'),0).any())
def on(Z):
    import d170;e=os.environ['E211_ND'];assert e in('0','1') and d170.DM==1 and 'sw194' in sys.modules
    if e=='0': print('[d211] subtractive dither at 2 bit (arm X)',flush=True);return
    r=put();torch2();print('[d211] arm B: no dither at 2 bit, nearest level at every width; kernels of',r,flush=True)
    import atexit,kern211 as K
    def end(): print('[d211] kernels that ran took it:',K._dith.hash is not None and all(m._dith is K._dith for m in held().values()),flush=True)      # hash: set when a launched kernel read it as its part
    atexit.register(end)
