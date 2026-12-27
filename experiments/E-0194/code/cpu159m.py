"""cpu159m.py (container, CPU): joint159m.py cpu159m -> go(): stubs of cpu159b.go (gates over all stores, every conversion against an own encode) on cpu158.go without tap157 (as cpu159.go), specs/c163m.json: JK by table, JK itself, GRAD, GRAD with middle widths (ends earlier), one prompt. Then JK by table = JK (codes of every head, KV blocks, bytes, conversion) and mk159m.py check
  dry SPEC   joint159m.py on a spec up to the first call of the engine"""
import os,sys,json
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    import inspect,cpu158,cpu159,cpu159b;s=inspect.getsource(cpu158.go)
    def cut(a,b,n):
        nonlocal s;assert s.count(a)==1 and s.count(b)==1,(a,b);i,j=s.index(a),s.index(b);assert i<j;s=s[:i]+n+s[j+len(b):]
    cut('    b0=tap157.install\n','tap157.install=install;','    ');cut("    M8.E=os.path.dirname(o)","print('[cpu] glue PASS')\n","    Mo.FIN(Mo,o)\n")
    for a,b in(("mk158 as M8,tap157;","mk158 as M8;"),("    for a,b in(('col(r,n+k)'","    rep('e.step(sl,None,N)','e.step(sl,None,N);Mo.HOOK(sl)')\n    for a,b in(('col(r,n+k)'")): assert s.count(a)==1,a;s=s.replace(a,b)
    Mo.HOOK=lambda sl:cpu159.hook(Mo,sl);Mo.FIN=fin;g=inspect.getsource;f=cpu158.go
    inspect.getsource=lambda o:s if o is f else g(o)
    try: cpu159b.go(Mo)
    finally: inspect.getsource=g
def fin(Mo,o):
    import numpy as np,cpu159,mk159m as M9;KV=cpu159.KV;rows=Mo.SPEC['rows'];i=[x['meta']['j'] for x in rows].index('HjK');t=[x['meta']['arm'] for x in rows].index('sT');C=Mo.S158.X.crc;B=sorted(b for r,b in KV if r==i);assert len(B)>10 and all(KV[i,b]==KV[t,b] for b in B) and (C[i]==C[t]).all() and (C[i][B]!=0).all();q=np.load(o+'.j107.npz');assert all((q[k][i]==q[k][t]).all() for k in('ledger','pw','n2')) and q['state'][i]==q['state'][t]>0
    for r in range(len(rows)):
        if r not in(i,t): assert any(KV[r,b]!=KV[i,b] or (C[r,b]!=C[i,b]).any() for b in B if (r,b) in KV)
    print(f'[cpu] JK by table = JK: codes of all 768 heads, KV blocks, bytes, widths, conversion the same after each of {len(B)} blocks; the other rows differ from it');d=os.path.dirname(o)+'/'
    for k in('.j107.npz','.s159.npz'): os.replace(o+k,d+'c163m.jsonl'+k)
    M9.E=d;M9.check('c163m');print('last cached tokens',np.load(d+'c163m.jsonl.j107.npz')['last'].tolist());print('[cpu] glue 159m PASS')
def dry(n):
    f=f'/SSD/actquant_rloop/E-0191/specs/{n}.json';d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint159m.py','--spec',f,'--out','/tmp/dry'];import joint159m;t,F=joint159m.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',n,len(d['rows']),'rows PASS',flush=True)
if __name__=='__main__': dry(sys.argv[2])
