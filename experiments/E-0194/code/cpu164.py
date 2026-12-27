"""cpu164.py (container, CPU): tests of step 164. joint164.py --tap cpu164 -> go(): cpu161.go (its text read at run time) on specs/c164.json; the stub's logits follow the share of KV at 3 and at 2 bit (units or blocks alike), then mk164.py check and same
  dry SPEC [--tap]   joint164.py on a spec file up to the first call of the engine"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    import mk164;s=open(os.path.join(HERE,'cpu161.py')).read();s=s[s.index('def go(Mo):'):s.index('def dry(')]
    for a,b in(("M8=as161.load('mk158')","M8=mk164.M8"),("/c161.jsonl'\",2)","/c164.jsonl'\",2)"),("'.s158.npz','.loss.npz')]\"","'.s158.npz','.loss.npz','.u164.npz')]\""),("M8.check('c161');Fin()","MK4.check('c164');MK4.same('c164');MK4.live('c164');Fin()"),("as161.loss('c161',","as161.loss('c164',"),("Fin=fin)","Fin=fin,MK4=mk164)"),
        ('    sub("    b0=tap157.install','    sub("float(Mo.J.led[r].b.count(w))","Mo.share(Mo.J.led[r],w)")\n    sub("    b0=tap157.install')): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    def live(n): import_=__import__('main164');import_.E=import_.M9.E=mk164.M8.E;import_.check(n,False)
    mk164.live=live;Mo.share=lambda L,w:len(L.b)*L.u.count(w)/64 if getattr(L,'unit',False) else float(L.b.count(w))
    ns=dict(__name__='cpu161go',os=os,sys=sys,json=json,types=__import__('types'),HERE=HERE,mk164=mk164);exec(compile(s,'cpu161.go','exec'),ns);ns['go'](Mo)
def dry(f,tap):
    d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint164.py','--spec',f,'--out','/tmp/dry'];import joint164;t,F=joint164.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g);tap and joint164.wrap(g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',os.path.basename(f),len(d['rows']),'rows PASS',flush=True)
if __name__=='__main__': dry(sys.argv[2],'--tap' in sys.argv)
