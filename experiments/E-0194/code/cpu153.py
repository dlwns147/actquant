"""cpu153.py: CPU tests of steps 153 / 150.
  as a module (joint153.py cpu153, spec $CPS153): cpu149.py's glue test (real Row, ledger, both stores, plans, finish; model and layer-step kernels stubbed; xl_layer -> xr_layer runs in the stub, so the split of writes between the constant sets is counted)
  cpu153.py split   the compensation kernel (cmp191k, CPU) launched once per constant set with MODE 0 in the other rows: each row = a single launch with its own constants (bytes of codes and X'), and with both sets equal = one launch for all rows"""
import sys,types,numpy as np
def go(Mo):
    import mk149,cpu149;mk149.NCONV=0;cpu149.go(Mo)
def split():
    import os,torch;D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','E-0191','code');sys.path[:0]=[D,D+'/../../E-0190/code',D+'/../../E-0190/codeq']
    import trishim190 as TS0;m=TS0.load_mods(('gdn98k','gdn98x','gdn126s','gdn190r','cmp191k'));K9=m.cmp191k;import test190s1 as TS
    torch.set_grad_enabled(False);cp=torch.device('cpu');M,H,Hk,ly=4,8,4,3;bits=[2,3,4,6,8,2,3,2];L,d0=TS.make_layer(bits,M,cp,13);inp=TS.inputs(M,H,Hk,cp,7);g=torch.Generator().manual_seed(1)
    co={k:torch.stack([.0*torch.rand(H),2*torch.rand(H,generator=g),2*torch.rand(H,generator=g)],1).contiguous() for k in('r','a')};tt=torch.arange(M,dtype=torch.int32)*7+37;X0=torch.randn(M,H,128,128,generator=g);Y0=.9*X0+.05*torch.randn(M,H,128,128,generator=g)
    mode=torch.tensor([2,2,2,1],dtype=torch.int32);on=torch.tensor([1.,0.,1.,1.])
    def run(c,md,d,X,cs): K9.comp(L,d,X,Y0,inp[1],inp[3],inp[4],c,cs,md,tt,.5,.05,ly,1,True,Hk)
    def fresh(): return {n:t.clone() for n,t in d0.items()},X0.clone(),torch.zeros(M,H,5)
    ref={}
    for k in co:
        d,X,cs=fresh();run(co[k],mode,d,X,cs);ref[k]=(d['codes'],X,cs)
    mr=torch.zeros_like(mode);mr.copy_(on);mr.mul_(mode);ma=mode-mr;d,X,cs=fresh();run(co['r'],mr,d,X,cs);run(co['a'],ma,d,X,cs);bad=0
    for r in range(M):
        k='r' if on[r] else 'a';ok=torch.equal(d['codes'][r],ref[k][0][r]) and torch.equal(X[r],ref[k][1][r]) and torch.allclose(cs[r],ref[k][2][r]);other=torch.equal(X[r],ref['a' if k=='r' else 'r'][1][r]);live=int(mode[r])>=2;bad+=not ok or (live and other)
        print(f'[cpu153] row {r} mode {int(mode[r])} loss {"on" if on[r] else "off"}: = single launch with set {k}: {ok}; differs from the other set: {not other} (must be {live}); rows of mode < 2 untouched: {live or torch.equal(X[r],X0[r])}')
    d,X,cs=fresh();run(co['a'],mr,d,X,cs);run(co['a'],ma,d,X,cs);ok=torch.equal(d['codes'],ref['a'][0]) and torch.equal(X,ref['a'][1]) and torch.equal(cs,ref['a'][2]);bad+=not ok;print('[cpu153] both sets equal: two launches = one, codes, X\' and counters bit for bit:',ok)
    print('[cpu153] split','PASS' if not bad else 'FAIL');sys.exit(bool(bad))
if __name__=='__main__' and sys.argv[1:]==['split']: split()
