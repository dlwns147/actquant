"""cpu175.py (container, CPU): joint175.py cpu175 -> go(): cpu158.go's stubs (its text read at run time: model, prefill, layer step, attention, br185's loop) on specs/c175.json. The stub's step puts the token into the ring and calls w5_write as attend() does; its logits move with what the ring and the blocks hold. Then mk175.py check on the output. FAULT = ring | kept | shadow puts one wrong value into the store at 700 tokens: the driver has to end with FAIL
  dry SPEC      joint175.py on a real spec up to the first call of the engine"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    import torch,mk175;s=open(os.path.join(HERE,'cpu158.py')).read();s=s[s.index('def go(Mo):'):s.index("if __name__=='__main__'")]
    def sub(a,b,n=1):
        nonlocal s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
    sub("/c158.jsonl'","/c175.jsonl'",2);sub("('.j107.npz','.r157.npz','.s158.npz')]","('.j107.npz','.r157.npz','.s158.npz','.w175.npz')]",2);sub("M8.check('c158')","CK()")
    sub("EF._pack_rows(s,sl_);return torch.randn(1,50,generator=g)+sig","Mo.stub_ring(lys,sl_,N);sig=sig+Mo.stub_sig(lys,N);EF._pack_rows(s,sl_);return torch.randn(1,50,generator=g)+sig")
    def ring(lys,sl,N):
        d=torch.tensor([sl.done.get(r,0) for r in range(N)])
        for L in lys.values(): Mo.w5_write(L,d,sl.lens-1,N)
        F=os.environ.get('FAULT');n=int(sl.lens[2]);L=lys[Mo.W5.a0]
        if n==700 and F=='ring': L.wk[2][0,(n-3)%256,5]*=1.01
        if n==700 and F=='kept': L.wv[4][:,(n-9)%256]=Mo.tcode(L.wv[4][:,(n-9)%256],4)
        if n==700 and F=='shadow': Mo.W5.sh[Mo.W5.a0,'K'][3][1,(n-3)%256]*=1.01
    Mo.stub_ring=ring;Mo.stub_sig=lambda lys,N:torch.stack([sum(L.wk[r].float().abs().mean()+L.wv[r].float().abs().mean() for L in lys.values()) for r in range(N)])
    ns=dict(__name__='cpu158go',os=os,sys=sys,json=json,types=__import__('types'),CK=lambda:mk175.check('c175'));import mk158;exec(compile(s,'cpu158.go','exec'),ns);ns['go'](Mo)
def dry(f):
    d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint175.py','--spec',f,'--out','/tmp/dry'];import joint175,joint158;t,F=joint175.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g);joint158.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',os.path.basename(f),len(d['rows']),'rows PASS',flush=True)
if __name__=='__main__': dry(sys.argv[2])
