"""test182.py (container, CPU): refill182.py + tap182.py + mk182.py on test179w.py's harness (real driver texts, ledgers, six stores, conversions, all checks; stub model and kernels). 2 texts x 9 rows, 700 new tokens, small caps; R50 and A50 given shorter texts, so that rows of one text end at different tokens
  1  the records: KL, log p at every read = computed again here from the logits the engine handed out; a path is off REF only where this test changes its logits: from its first lowering on
  2  mk182.py check (bytes, widths, ends, REF bit for bit before the first lowering)        3  the same check REFUSES a record in which one path differs one read too early
NOT covered: kernels, captured graph, model, memory: run182.sh s182"""
import os,sys,json,random
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);W=os.environ.setdefault('T179_DIR','/tmp/test182');os.makedirs(W,exist_ok=True);_t=open(HERE+'/test179w.py').read();_a='_q=_q.replace(a_,"""'
assert _t.count(_a)==1;_t=_t.replace(_a,_a+"""_r("x=CUR['x']=byid[tuple(ids)]","x=CUR['x']=rows[g['RF'].slot]");_r(";assert len(byid)==len(rows)","");_r("num=lambda x:zlib.crc32(x['rid'].encode())","num=lambda x:zlib.crc32(x['group'].encode())")
""");_me182=__name__;__name__='test179w_part';exec(compile(_t,HERE+'/test179w.py','exec'),globals());__name__=_me182
import numpy as np,mk182 as M2
def build():
    D=M2.setup();S=D[0];r=random.Random(182);R=[]
    for g,p in(('t0',57),('t1',130)):
        x=dict(group=g,prompt_ids=[r.randrange(39) for _ in range(p)],hist=[r.randrange(39) for _ in range(700)],seed=1,src='test');q,_=M2.group(D,x,700,lambda c,p:int(S.UB+S.WIN+{.6:2.,.5:1.}[c]*S.B4))
        for y in q:
            n={'R50':500,'A50':600}.get(y['meta']['arm'])
            if n: y.update(hist=y['hist'][:n],n_end=n,t_b=n);y['meta']['tab']=[t for t in y['meta']['tab'] if t[0]<=p+n-1]
        [y['meta'].update(end=1<<30) for y in q];R+=q
    M2.see(S,R,'t182')
    if not os.path.exists(M2.CF): np.savez(M2.CF,**{f's{w}':np.ones(768,bool) for w in(6,4,3,2)})
    return dict(K.HEAD['j'],driver='joint179w',mid=MID,cells='cells182.npz',drop=[],kvsign=1,mf=len(R),rows=R)
def main_():
    import torch,refill182 as RR;S=build();f=W+'/t182.json';o=W+'/t182.jsonl';json.dump(S,open(f,'w'));env(S);sys.argv=['refill182.py','--spec',f,'--out',o,'--no-graph'];M,g=RR.load(S);G[0]=g;X=S['rows'];stub(g,S['driver'],X,len(X),o);LG={}
    EI=g['EI'];b0=EI.build
    def build_(*a,**k):      # the logits a row gets: the text's own, and from its first lowering on a shift of its own
        eng,ctx=b0(*a,**k);pf,st=eng.prefill,eng.step
        def prefill(ids,*a,**k): r=M.RF.slot;c,l=pf(ids,*a,**k);LG[r,len(ids)-1]=l.reshape(-1).float().clone();return c,l
        def step(sl,toks,m=None):
            n=[int(sl.lens[r]) if sl.items[r] is not None else None for r in range(len(X))];y=st(sl,toks,m).clone();s=y.shape
            y=y.reshape(len(X),-1)
            for r,x in enumerate(X):
                if n[r] is None: continue
                T_=x['meta']['tab']
                if T_ and n[r]>=T_[0][0]: y[r]+=.3*torch.randn(y.shape[1],generator=torch.Generator().manual_seed(1000*n[r]+r))
                LG[r,n[r]]=y[r].float().clone()
            return y.reshape(s)
        eng.prefill,eng.step=prefill,step;return eng,ctx
    EI.build=build_;T=RR.tap(g);g['main']();assert T.done;z=dict(np.load(o+'.r157.npz').items());ref={x['group']:r for r,x in enumerate(X) if x['meta']['arm']=='REF'};w=e=0.;c=0
    for r,x in enumerate(X):
        p=len(x['prompt_ids']);txt=x['prompt_ids']+x['hist'];last=p+x['n_end']-2;assert np.isnan(z['kl'][r,last+1:]).all() and np.isnan(z['kl'][r,:p-1]).all()
        for n in range(p-1,last+1): a,b=(torch.log_softmax(LG[q,n].double(),-1).numpy() for q in(ref[x['group']],r));w=max(w,abs((np.exp(a)*(a-b)).sum()-z['kl'][r,n]));e=max(e,abs(b[txt[n+1]]-z['lp'][r,n]));c+=1
    ok=w<1e-5 and e<1e-5;print(f'[test182] 1: KL and log p at {c} reads of {len(X)} rows (ends {sorted({x["n_end"] for x in X})}) = computed again from the logits: apart by at most {w:.1e}, {e:.1e}:','PASS' if ok else 'FAIL');end(ok)
def end(ok):
    f=W+'/t182.json';o=W+'/t182.jsonl';X=json.load(open(f))['rows'];z=dict(np.load(o+'.r157.npz').items());z0=dict(z,kl=z['kl'].copy());K.SP=K.OUT=W;M2.check(['t182']);r=next(i for i,x in enumerate(X) if x['meta']['arm']=='Q60');n=X[r]['meta']['tab'][0][0];z['kl'][r,n-1]=1e-3;np.savez(o+'.r157.npz',**z)
    try: M2.check(['t182']);bad=True
    except AssertionError: bad=False
    np.savez(o+'.r157.npz',**z0);print('[test182] 3: a path off REF one read too early is refused:','FAIL' if bad else 'PASS');print('[test182]','ALL PASS' if ok and not bad else 'FAIL');sys.exit(not ok or bad)
if __name__=='__main__': end(True) if sys.argv[1:]==['check'] else main_()      # check: parts 2 and 3 again on the outputs of a run whose part 1 passed
