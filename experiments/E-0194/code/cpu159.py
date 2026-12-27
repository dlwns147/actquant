"""cpu159.py (container, CPU): tests of step 159
  joint159.py cpu159 -> go(): cpu158.go's stubs (its text read at run time; without tap157) on specs/c159.json: JK by table, JK itself (HjK), GRAD, JLg on one prompt; JLg ends 748 tokens before the others while heads are in both stores. Every conversion against sw194.to_b, then
     JK by table = JK: codes of every head, KV blocks and bytes after every block; mk159.py check
  dry SPEC   joint159.py on a spec file up to the first call of the engine (its own checks of spec and plans, install)"""
import os,sys,json,zlib
HERE=os.path.dirname(os.path.abspath(__file__))
def go(Mo):
    s=open(os.path.join(HERE,'cpu158.py')).read();s=s[s.index('def go(Mo):'):s.index("if __name__=='__main__'")]
    def cut(a,b,n):
        nonlocal s;assert s.count(a)==1 and s.count(b)==1,(a,b);i,j=s.index(a),s.index(b);assert i<j;s=s[:i]+n+s[j+len(b):]
    cut('    b0=tap157.install\n','tap157.install=install;','    ');cut("    M8.E=os.path.dirname(o)","print('[cpu] glue PASS')\n","    Fin(Mo,o)\n");a="import torch,numpy as np,mk158 as M8,tap157;";assert s.count(a)==1;s=s.replace(a,"import torch,numpy as np;")
    a="    b0=";assert a not in s;a="    for a,b in(('col(r,n+k)'";assert s.count(a)==1;s=s.replace(a,"    rep('e.step(sl,None,N)','e.step(sl,None,N);Mo.HOOK(sl)')\n"+a);Mo.HOOK=lambda sl:hook(Mo,sl);ns=dict(__name__='cpu158go',Fin=fin,os=os,sys=sys,json=json);import types;ns['types']=types;exec(compile(s,'cpu158.go','exec'),ns);ns['go'](Mo)
KV={}
def hook(Mo,sl):
    import numpy as np;S=Mo.S158;N=len(sl.items);live=[r for r in range(N) if sl.items[r] is not None]
    if S.X.crc is None: S.X.crc=np.zeros((N,40,24,32),np.uint32)
    S.stored(sl,live)
    for r in live:
        n=int(sl.lens[r])
        if n%128==0 and n>=256:
            c=0;b=(n-128)//128
            for i in sorted(Mo.J.ov):
                for ro in 'KV': c=zlib.crc32(Mo.oget(i,r,ro,0,b).contiguous().view(Mo.torch.uint8).numpy(),c)
            KV[r,b]=c
def fin(Mo,o):
    import numpy as np,mk159 as M9,shutil;rows=Mo.SPEC['rows'];i=[x['meta']['j'] for x in rows].index('HjK');t=[x['meta']['arm'] for x in rows].index('sT');C=Mo.S158.X.crc;B=sorted(b for r,b in KV if r==i);assert len(B)>10 and all(KV[i,b]==KV[t,b] for b in B) and (C[i]==C[t]).all() and (C[i][B]!=0).all();q=np.load(o+'.j107.npz');assert all((q[k][i]==q[k][t]).all() for k in('ledger','pw','n2')) and q['state'][i]==q['state'][t]>0
    g=[r for r in range(len(rows)) if r not in(i,t)];assert all(any(KV[r,b]!=KV[i,b] or (C[r,b]!=C[i,b]).any() for b in B if (r,b) in KV) for r in g);print(f'[cpu] JK by table = JK: codes of all 768 heads, KV blocks, bytes, widths, conversion at {int(q["state"][i])} the same after each of {len(B)} blocks; GRAD and JLg differ from it');d=os.path.dirname(o)+'/'
    for k in('.j107.npz','.s158.npz'): os.replace(o+k,d+'c159.jsonl'+k)
    M9.E=d;M9.check('c159');print('last cached tokens',np.load(d+'c159.jsonl.j107.npz')['last'].tolist());print('[cpu] glue PASS')
def dry(f):
    d=json.load(open(f));os.environ.update(E93_MF=str(len(d['rows'])),E191_CMP=d['cmp']);sys.argv=['joint159.py','--spec',f,'--out','/tmp/dry'];import joint159;t,F=joint159.text();g=dict(__name__='drv',__file__=F);exec(compile(t,f,'exec'),g)
    class Done(Exception): pass
    def bm(): g['BN'].install();raise Done
    g['BN'].main=bm
    try: g['main']();raise SystemExit('the engine was never called')
    except Done: print('[cpu dry]',os.path.basename(f),len(d['rows']),'rows PASS',flush=True)
if __name__=='__main__': dry(sys.argv[2])
