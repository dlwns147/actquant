"""cpu164m.py (container, CPU): tests of step 164 M. joint164m.py --tap cpu164m -> go(): cpu158.go's text with the changes of cpu161.go, cpu164.go and cpu159b.go (all read at run time) on specs/c164m.json, then mk164m.py's checks
  dry SPEC [--tap]"""
import os,sys,json,types,inspect
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    import torch,mk164m as M,cpu159b,cpu158;box={}
    # cpu159b.go builds the text for stores in any number and runs it: take the text, run it here with the further changes
    s=inspect.getsource(cpu159b.go);a="ns=dict(vars(cpu158));exec(s,ns);ns['go'](Mo)";assert s.count(a)==1;s=s.replace(a,"BOX['s']=s");b="s=inspect.getsource(cpu158.go)";assert s.count(b)==1;ns=dict(vars(cpu159b),BOX=box);exec(s,ns);ns['go'](Mo);s=box['s']
    def rep(a,b,k=1):
        nonlocal s;assert s.count(a)==k,(s.count(a),a);s=s.replace(a,b)
    rep('mk159b as M8','mk164m as MQ');s=s.replace('M8.E=os.path.dirname(o)','MQ.B9.E=MQ.M8.E=MQ.MK.E=os.path.dirname(o)');rep("M8.check('c159b')","MQ.check('c164m');Fin()");s=s.replace('c159b','c164m');rep("('.j107.npz','.r157.npz','.s159.npz')]","('.j107.npz','.r157.npz','.s159.npz','.loss.npz','.u164.npz')]",2);rep("float(Mo.J.led[r].b.count(w))","Mo.share(Mo.J.led[r],w)")
    # cpu161.go: the extra loss acts in the stub too, and is taken back; </think> at the text's own place
    c=inspect.getsource(__import__('cpu161').go);i=c.index('    sub("    b0=tap157.install\\n","""');add=c[i:c.index('""")\n',i)].split('"""',1)[1]
    a="for D in(st,W.d) for q in range(24)];";assert add.count(a)==1;add=add.replace(a,"for D in(st,W.d,*(m_.d for m_ in Mo.S158.X.M)) for q in range(24)];");rep("    b0=tap157.install\n",eval('"""'+add+'"""'))
    def fin():
        M.loss('c164m',{x['rid']:dict(gen=[0]+x['hist'][1:]) for x in Mo.SPEC['rows']});import main164 as A;A.E=A.M9.E=M.M8.E;A.check('c164m',False)
    Mo.share=lambda L,w:len(L.b)*L.u.count(w)/64 if getattr(L,'unit',False) else float(L.b.count(w));Mo.XL.chk=True;ns=dict(vars(cpu158),Fin=fin);exec(compile(s,'cpu158.go(m)','exec'),ns);ns['go'](Mo)
def dry(f,tap):
    d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint164m.py','--spec',f,'--out','/tmp/dry'];import joint164m;t,F=joint164m.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g);tap and joint164m.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',os.path.basename(f),len(d['rows']),'rows PASS',flush=True)
if __name__=='__main__': dry(sys.argv[2],'--tap' in sys.argv)
