"""read108.py read [OPEN] | causal (host): step 108, frozen readings.
Input E-0191/out/f/p108_*.npz of runaway108.py (parts of texts and / or widths; put together by text and width; a text or width twice is an error; fewer than 32 texts or 5 widths is said and gives no verdict)
a = closed / open squared error, per text; runaway pair: median over texts a >= 4 at 2,048 AND larger there than the median at 256. OPEN raw (default) | pure | grid = how the open-loop error was made (runaway108.py), one at a time
read: (1) runaway pairs per width; (2) the 58 protected heads (>= 6 bits in HX1017, A2 and DB7, = mk103c.py) at 4 bit against the other 710; pairs of DB7, HX1017, A2, S59b, G59b that are runaway pairs; every runaway head at 4 bit with a(t); writes E-0194/heads108_OPEN.json for mk108.py
causal: panel damage of U4 with the runaway heads at 6 bit (n108_U4A) and with as many quiet heads of the 58 at 6 bit (n108_U4B), against U4 (n103_U4_none)"""
import sys,os,glob,json,numpy as np
A=next((p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0191')),'');PL=('DB7','HX1017','A2','S59b','G59b')
KEY=('ec','eo','wc','wo','sc','so')
def load(fs):
    """parts -> one record sorted by text, widths ascending"""
    Z=[dict(np.load(f)) for f in fs];assert Z,'no parts';g=sorted({str(x) for z in Z for x in z['groups']});W=sorted({int(x) for z in Z for x in z['widths']});mk,op=Z[0]['marks'],[str(x) for x in Z[0]['open']];o={}
    for z in Z:
        assert np.array_equal(z['marks'],mk) and [str(x) for x in z['open']]==op,'parts of different runs';i=[g.index(str(x)) for x in z['groups']];w=[W.index(int(x)) for x in z['widths']]
        for k in KEY:
            y=z[k];y=y if k in('eo','wo','so') else y[...,None];a=o.setdefault(k,np.full((len(g),*y.shape[1:4],len(W),y.shape[-1]),np.nan))
            for q,t in enumerate(i): assert np.isnan(a[t][...,w,:]).all(),('text and width twice',g[t],z['widths']);a[t][...,w,:]=y[q]
        s=o.setdefault('S2',np.full((len(g),*z['S2'].shape[1:]),np.nan))
        for q,t in enumerate(i): assert np.isnan(s[t]).all() or np.allclose(s[t],z['S2'][q],rtol=1e-4),('S2 differs',g[t]);s[t]=z['S2'][q]
    assert not any(np.isnan(o[k]).any() for k in o),'some text lacks a width';return dict(o,groups=g,widths=W,marks=[int(x) for x in mk],open=op)
def judge(Z,op):
    """-> median a [mark, layer, head, width], runaway [layer, head, width], a per text"""
    i=Z['open'].index(op);m=Z['marks']
    with np.errstate(divide='ignore',invalid='ignore'): a=Z['ec'][...,0]/Z['eo'][...,i]
    a[:,0]=1;assert np.isfinite(a).all(),'open-loop error 0 or a value not finite';d=np.median(a,0);return d,(d[m.index(2048)]>=4)&(d[m.index(2048)]>d[m.index(256)]),a
def bits(p):
    """widths [24, 32] of a plan, from the panel records of step 103"""
    B=[np.load(f)['bits'] for f in sorted(glob.glob(A+f'E-0194/b/n103_{p}*.jsonl.n103.npz')) if str(np.load(f)['plan'])==p];assert B and all(np.array_equal(b,B[0]) for b in B),p;return B[0].astype(int)
def lists(run,S,seed=108):
    """runaway heads at 4 bit; as many heads of S that do not run away: same layer first, then the nearest one (as mk103c.py)"""
    A_=np.argwhere(run).tolist();free=S&~run;g=np.random.default_rng(seed);B=[]
    for l,h in A_:
        for d in range(24):
            c=[(x,y) for x in sorted({l-d,l+d}) if 0<=x<24 for y in range(32) if free[x,y]]
            if c: q=c[g.integers(len(c))];B.append(list(map(int,q)));free[q]=False;break
    return [list(map(int,x)) for x in A_],sorted(B)
def read(op='raw'):
    Z=load(sorted(glob.glob(E_+'E-0191/out/f/p108_*.npz')));full=len(Z['groups'])==32 and Z['widths']==[2,3,4,6,8];a,run,_=judge(Z,op);W,m=Z['widths'],Z['marks'];B={p:bits(p) for p in PL};S=np.stack([B[p] for p in('HX1017','A2','DB7')]).min(0)>=6;assert S.sum()==58;i=Z['open'].index(op);r4=run[...,W.index(4)]
    print(f'texts {len(Z["groups"])}, widths {W}, open-loop error: {op} (on file: {Z["open"]})'+('' if full else ' -- NOT COMPLETE, NO VERDICT'))
    rel=np.median(Z['ec'][...,0]/Z['S2'][...,None],0);ro=np.median(Z['eo'][...,i]/Z['S2'][...,None],0);print('(1) runaway pairs per width',{w:int(run[...,k].sum()) for k,w in enumerate(W)},'of 768 each; median a(t) over heads',{w:dict(zip(m[1:],np.median(a[1:,...,k],(1,2)).round(2).tolist())) for k,w in enumerate(W)})
    print('    median relative squared error over heads at each mark: closed',{w:np.median(rel[...,k],(1,2)).round(5).tolist() for k,w in enumerate(W)},'open',{w:np.median(ro[...,k],(1,2)).round(5).tolist() for k,w in enumerate(W)});print('    runaway pairs by layer',{w:{int(l):int(n) for l,n in enumerate(run[...,k].sum(1)) if n} for k,w in enumerate(W)})
    n,o=int(r4[S].sum()),int(r4[~S].sum());p,q=n/58,o/710;ok=n>=5 and p>=5*q;print(f'(2) at 4 bit: {n} of the 58 protected heads run away ({100*p:.1f} %), {o} of the other 710 ({100*q:.2f} %)'+(f', {p/q:.1f} times' if q else ''));print('FROZEN (2):',('HOLDS (>= 5 of the 58, share >= 5 times the rest)' if ok else 'FAILS: own feedback is not the cause') if full else 'no verdict, not complete')
    print('(3) runaway pairs in the plans',{x:(lambda y:f'{len(y)} {y}' if len(y)<13 else f'{len(y)}')([(int(l),int(h),int(b[l,h])) for l in range(24) for h in range(32) if run[l,h,W.index(b[l,h])]] if set(b.ravel())<=set(W) else 'widths missing') for x,b in B.items()})
    k=W.index(4);t=m.index(2048);sc=np.median(Z['sc'][...,0]/Z['so'][...,i],0);print('runaway heads at 4 bit (layer, head, in the 58): a at',m[1:],'| relative squared error at the last mark | code step against the exact state\'s at 2,048 | runs away at 6 bit too')
    for l,h in np.argwhere(r4): print(f'  {l:2d} {h:2d} {"58" if S[l,h] else "  "}',a[1:,l,h,k].round(2).tolist(),f'| {rel[-1,l,h,k]:.4f} | {sc[t,l,h,k]:.2f} |',bool(6 in W and run[l,h,W.index(6)]))
    x=[(l,h) for l,h in np.argwhere(S&~r4)];print('the 58 that do not run away at 4 bit, a at 2,048:',sorted([round(float(a[t,l,h,k]),2) for l,h in x])[::-1])
    if full: u,v=lists(r4,S);f=E_+f'E-0194/heads108_{op}.json';json.dump(dict(open=op,runaway=u,quiet=v),open(f,'w'));print(f'wrote {f}: {len(u)} runaway heads, {len(v)} quiet ones of the 58'+('' if len(u)==len(v) else ' -- FEWER THAN ASKED FOR: the 58 hold no more; the two arms are of unequal size'))
def causal():
    g=lambda n:np.load(E_+f'E-0194/b/{n}.jsonl.n103.npz')
    def dam(n):
        z=g(n);assert bool(z['ok']) and len(z['texts'])==32,n;return z['dam'][:,[str(x) for x in z['lanes']].index('none'),:,0].mean(0),z['s'].tolist()
    a,s=dam('n103_U4_none');b,sb=dam('n108_U4A');c,sc=dam('n108_U4B');assert s==sb==sc;x,y=1-b/a,1-c/a;print('mean KL at s',s,': U4',a.round(4).tolist(),'| runaway heads at 6 bit',b.round(4).tolist(),'| quiet ones',c.round(4).tolist());print('damage taken away: runaway',(100*x).round(0).tolist(),'% quiet',(100*y).round(0).tolist(),'%');print('FROZEN (3):','THE RUNAWAY HEADS ARE THE CAUSE' if (x>=.7).all() and (y<=.3).all() else 'NOT MET at every s; over all s together %.0f %% and %.0f %%'%(100-100*b.sum()/a.sum(),100-100*c.sum()/a.sum()))
E_=os.environ.get('R108_ROOT',A)
if __name__=='__main__':
    q=sys.argv[1:];assert q and q[0] in('read','causal'),__doc__;globals()[q[0]](*q[1:])
