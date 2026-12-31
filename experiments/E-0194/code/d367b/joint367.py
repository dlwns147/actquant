"""joint367.py (step 367, 2611.38968 static, its OWN state code + the PW queue): joint179f.py's driver (text read, nothing edited; KV, window, queue, end rule as there) with the state coded by hybridquant's asymmetric code (asym367.py; kernel gdn367.py) at every token, one width for all heads.
What changes: (1) the state launch of each layer; (2) what a prompt leaves: the engine's join as before, then the EXACT state at the prompt's end coded once by asym367.put, over the GGA codes; (3) the ledger: 2,048 b + 512 + 2,112 B a head.
CHECKS, each a fault of the run: every prompt's codes against fake_quant (24 layers); every K367_EVERY (256) steps, first 12 steps too, layer 23 of up to 4 live rows: stored values = fake_quant of the matrix the kernel coded, bit for bit. Counts are printed at the end ([k367])
Runs through refill367.py --driver joint367; head: plan G79u<b>, codec asym, cmp NONE, pb = asym367.state(b)"""
import os
class K: sl=None;b=0;mul=0;n=join=look=rows=0;SS=None;every=int(os.environ.get('K367_EVERY','256'))
def step(qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,mode,j):
    """in place of gdn126s.step in joint166.step_near; run eagerly and while the graph is captured"""
    import gdn367;gdn367.step(qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,mode,K.b,K.mul)
    if j==23: K.SS=SS
def on(eng,J,spec):
    import torch,atexit,asym367 as A
    st=eng.state_store;B={A.uniform(L) for L in st.lay.values()};assert len(B)==1 and len(st.lay)==24,('one width for all heads',B);K.b=B.pop();assert spec['pb']==A.state(K.b) and not spec.get('ledger_state'),('bytes',spec['pb'],A.state(K.b));K.mul=A.product(eng.dev,K.b);j0,s0=st.join,eng.step
    def join(sl,r,c1):
        y=j0(sl,r,c1)
        for j,d in sl.state['S'].items():
            if 'asz' not in d: d['asz']=torch.zeros(d['codes'].shape[0],st.lay[j].H,128,2,device=eng.dev)
            A.put(st.lay[j],d,r,d['f32'][r])      # f32 = the exact state at the prompt's end (ls126.join)
        K.join+=1;return y
    def step(sl,toks,m=None):
        K.sl=sl;y=s0(sl,toks,m);K.n+=1
        if K.n<=12 or K.n%K.every==0:
            r=[r for r,x in enumerate(sl.items) if x is not None][:4]
            if r:
                v=A.stored(st.lay[23],sl.state['S'][23],r);w=A.fq(K.SS[torch.tensor(r,device=eng.dev)],K.b);K.look+=1;K.rows+=len(r)
                if not (torch.equal(v,w) and bool(v.any())):
                    X=K.SS[torch.tensor(r,device=eng.dev)]
                    for i_,h_ in (v!=w).flatten(2).any(-1).nonzero().tolist():
                        x_,v_,w_=X[i_,h_],v[i_,h_],w[i_,h_];d_=v_!=w_;print('[d367] step',K.n,'slot',r[i_],'row',sl.items[r[i_]]['x']['rid'],'head',h_,'differ',int(d_.sum()),'exact: finite',int(torch.isfinite(x_).sum()),'nan',int(x_.isnan().sum()),'largest',float(x_[torch.isfinite(x_)].abs().max()) if torch.isfinite(x_).any() else None,'| stored nan',int(v_.isnan().sum()),'inf',int(v_.isinf().sum()),'| fake_quant nan',int(w_.isnan().sum()),'inf',int(w_.isinf().sum()),'| finite in both and unlike',int((d_&torch.isfinite(v_)&torch.isfinite(w_)).sum()),'largest zero point',float(sl.state['S'][23]['asz'][r[i_],h_,:,1].abs().max()),'other heads largest',[round(float(q),1) for q in X[i_].flatten(1).abs().amax(-1)],flush=True)
                if True: J.bad.append(('state codes differ from hybridquant',K.n,r,int((v!=w).sum())))
        return y
    st.join,eng.step=join,step;print(f'[k367] state code: hybridquant asymmetric, {K.b} bit, scale and zero a row of 128 (FP32), {A.head(K.b)} B a head with the queue, state {A.state(K.b)} B; division by {2**K.b-1} as a {"product" if K.mul else "quotient"} (torch here)',flush=True)
    class Bad(list):                                   # p182: a slot is used again by later texts, so each fault is told with the text that is in it NOW, its length, and whether its state is still finite
        def append(self,x):
            list.append(self,x);q=x[2] if x[0].startswith('state codes') else [x[1]] if x[0]=='stored blocks' else []
            for r in q:
                it=K.sl.items[r];z=[int((~torch.isfinite(d['asz'][r])).any()) for d in K.sl.state['S'].values()];_=0
                print('[d367] FAULT',x[0],'step',K.n,'slot',r,'text',it['x']['rid'] if it else None,'length',int(K.sl.lens[r]),'layers with a scale or zero not finite',sum(z),'of',len(z),'DEAD' if sum(z) else 'FINITE',flush=True)
    J.bad=Bad(J.bad)
    def allbad():
        import collections;c=collections.Counter((x[0],x[1] if x[0]=='stored blocks' else None) for x in J.bad);print('[d367] ALL faults by kind and row:',{str(k):v for k,v in sorted(c.items(),key=str)},flush=True)
    atexit.register(allbad)
    atexit.register(lambda:print(f'[k367] prompts coded by hybridquant: {K.join} (24 layers each, = fake_quant bit for bit); {K.n} steps, looked at {K.look} times, {K.rows} rows: stored = fake_quant of the coded matrix unless a FAULT is told above',flush=True))
def text():
    import joint179f;s,F=joint179f.text()
    for a,b in(("GS.step(qc,kc,vc,gc,bc,o,L,d,SS,L.xcls,l2,m,Hh,Hk,DK,DV,MM,NW=NW,nw=NWC,per=PER,mode=mode.clamp(max=1),msel=1);L32","__import__('joint367').step(qc,kc,vc,gc,bc,o,L,d,SS,l2,m,Hh,Hk,DK,DV,MM,mode.clamp(max=1),j);L32"),
        ("        eng,ctx=b0(*a,**k);st=eng.step;dev=eng.dev;XL.m=","        eng,ctx=b0(*a,**k);__import__('joint367').on(eng,J,SPEC);st=eng.step;dev=eng.dev;XL.m="),
        ("HB=lambda b:b*2048+256+(1024 if b==2 else 256)","HB=lambda b:b*2048+512"),("(S['cmp'],S['codec'])==('NONE','nearest')","(S['cmp'],S['codec'])==('NONE','asym')"),("SPEC['codec'] in('comp','nearest')","SPEC['codec'] in('comp','asym')"),
        ("codec nearest rounding + FP8 queue of 8 writes (E-0189 n-*)","codec: asymmetric code of 2611.38968 + FP8 queue of 8 writes (joint367)")): assert s.count(a)==1,('joint367: a text it reads has changed',s.count(a),a);s=s.replace(a,b)
    return s,F
