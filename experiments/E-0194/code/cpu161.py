"""cpu161.py (container, CPU): tests of step 161
  joint161.py --tap cpu161 -> go(): cpu158.go's stubs (its text read at run time) on specs/c161.json with cpu149.py's stub of the extra loss: both stores scaled by xl_layer before the read, put back after; </think> at written token 900. Every conversion against sw194.to_b, then as161.py's check of table, bytes, widths, heads and the loss per head
  dry SPEC [--tap]   joint161.py on a spec file up to the first call of the engine (its own checks of spec, plans, constants)      wid   wid161.json = the widths in A2.pt"""
import os,sys,json,types
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    import as161;M8=as161.load('mk158');s=open(os.path.join(HERE,'cpu158.py')).read();s=s[s.index('def go(Mo):'):s.index("if __name__=='__main__'")]
    def sub(a,b,n=1):
        nonlocal s;assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
    sub("/c158.jsonl'","/c161.jsonl'",2);sub("('.j107.npz','.r157.npz','.s158.npz')]","('.j107.npz','.r157.npz','.s158.npz','.loss.npz')]",2);sub("M8.check('c158')","M8.check('c161');Fin()")
    sub("    b0=tap157.install\n","""    rep("C.BUF.setdefault('Y',z(N,32,128,128))\\n","C.BUF.setdefault('Y',z(N,32,128,128));ax=[(D[q]['aux'],D[q]['aux'].clone()) for D in(st,W.d) for q in range(24)];[Mo.xl_layer(q,lay[q],st[q]) for q in range(24)]\\n")
    rep("            d170.TT.add_(1)\\n","            [x.copy_(y) for x,y in ax];d170.TT.add_(1)      # the stub writes no new codes\\n")
    rep("it['_gen'].append(0)","it['_gen'].append((list(it['x']['hist'])+[0])[len(it['_gen'])])")
    b0=tap157.install
""")
    rows=Mo.SPEC['rows'];fin=lambda:as161.loss('c161',{x['rid']:dict(gen=[0]+x['hist'][1:]) for x in rows});Mo.XL.chk=True;ns=dict(__name__='cpu158go',os=os,sys=sys,json=json,types=types,Fin=fin);exec(compile(s,'cpu158.go','exec'),ns);ns['go'](Mo)
def dry(f,tap):
    d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint161.py','--spec',f,'--out','/tmp/dry'];import joint161,joint158;t,F=joint161.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g);tap and joint158.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',os.path.basename(f),len(d['rows']),'rows PASS',flush=True)
def wid():
    import torch,numpy as np;p=torch.load('/SSD/actquant_rloop/E-0194/A2.pt',map_location='cpu',weights_only=False)['plan'];w=[int(b) for q in sorted(p) for b in np.asarray(p[q][0])];assert w==json.load(open(os.path.join(HERE,'wid161.json')))['A2'];print('wid161.json = A2.pt PASS')
if __name__=='__main__': wid() if sys.argv[1]=='wid' else dry(sys.argv[2],'--tap' in sys.argv)
