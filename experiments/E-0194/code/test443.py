"""test443.py specs | unit [cpu] | read (container; k443.sh s443 runs all three; step 443): the write rule a head (kern443.py, fuse443.py, fill443.py, cut443.py, joint443.py)
 specs  s443a .. g from the first 8 rows of q179kr6Of.json: its table in the fewest events (mk346.events), the first at the prompt's end, then one a block, so state heads and KV units go down all through 700 new tokens; 4 slots
         a each | b mix, wf = [] | c fill | d mix, wf = all 768 | e mix: Wa Wa Wa Wb | f each, fill, Wa, Wb in one batch | g four short texts under Wa, Wb, Wb, each, then the four rows of f in their slots
         Wa = 384 heads at random, Wb = all but 77 at random; both hold pairs whose even head alone, and whose odd head alone, is a fill head
 unit   no model; stores and inputs of test300.py (text read here, not edited), plain codec (d399.on). Every row gets the SAME stored state and the SAME inputs, 36 writes, three width cuts at writes 11, 20, 29: rows each, fill, Wa, heads of odd
         number only, the rest of Wa. After every write each fill head of a mixed row is held against the fill row, each other head against the each row: output, codes, scales, queue / ring slots, counts, phase, by byte
         then Wa alone, its launches cut down to the heads of each rule and its width cuts made together (cut443.py): the same bytes as in the first batch
         then the time of the state write at 100 rows in a CUDA graph
         cpu: kernel sources by trishim190.py, 1 layer, 4 heads, 30 writes, no time
 read   the seven runs against each other. Lines '[t443] N ..: PASS | FAIL', N = 1 .. 6, and last 'test443 read PASS | FAIL'"""
import os,sys,json,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);O='/SSD/actquant_rloop/E-0194/b/';LG='/SSD/actquant_rloop/E-0191/logs/';NEW=700
def say(n,what,ok,num): print(f'[t443] {n} {what}: {num}: {"PASS" if ok else "FAIL"}',flush=True);return ok
def masks():
    import numpy as np
    r=np.random.RandomState(443);a,b=np.zeros(768,bool),np.ones(768,bool);a[r.permutation(768)[:384]]=True;b[r.permutation(768)[:77]]=False
    for m in(a,b): q=m.reshape(-1,2);assert (q[:,0]&~q[:,1]).sum()>10 and (q[:,1]&~q[:,0]).sum()>10
    return a,b
# ---------------------------------------------------------------- specs
def specs(write=True):
    import copy,numpy as np,mk179 as K9;from mk346 import events;from verify207 import walk
    D=json.load(open(f'{K9.SP}/q179kr6Of.json'));X=D['rows'][:8];tab=X[0]['meta']['tab'];p=len(X[0]['prompt_ids']);assert all(x['meta']['tab']==tab and len(x['prompt_ids'])==p and x['meta']['wr']=='fill' for x in X)
    E=events(tab);b=128*(p//128+1);at=[p]+[b+128*i for i in range(len(E)-1)];T=[]
    for n,(v,l) in zip(at,E):
        g={};[g.setdefault(z,[]).append(h) for h,z in sorted(v.items())];e={}
        if g: e['v']=[[w,k,hs] for (w,k),hs in sorted(g.items(),reverse=True)]
        if l: e['l']=[[*u,w] for u,w in sorted(l.items())]
        if n<p+NEW-1: T.append([n,e])
    M=max(v[0] for v in walk(T,D['k0'],p,p+NEW,1<<60).values())+(1<<20);wa,wb=([int(h) for h in np.nonzero(m)[0]] for m in masks());each,fill,A,B=('each',None),('fill',None),('mix',wa),('mix',wb)
    # + 1 MiB (r5485): the walk counts the first cuts as made at the prompt's end, the driver's ledger looks just before them (55,808 B more)
    def row(i,rule,n=NEW):
        x=copy.deepcopy(X[i]);m=x['meta'];m.pop('len0',None);x['n_end']=n;m.update(tab=T,M=M,last=p+n-1,wr=rule[0],arm='s443',label='step443',by='test443.py')
        if rule[1] is not None: m['wf']=rule[1]
        return x
    R=dict(a=[each]*4,b=[('mix',[])]*4,c=[fill]*4,d=[('mix',list(range(768)))]*4,e=[A,A,A,B],f=[each,fill,A,B]);S={k:[row(i,r) for i,r in enumerate(v)] for k,v in R.items()};S['g']=[row(4+i,r,n) for i,(r,n) in enumerate(((A,140),(B,160),(B,180),(each,200)))]+[row(i,r) for i,r in enumerate(R['f'])]
    for k,v in S.items():
        f=f'{K9.SP}/s443{k}.json'
        if write: assert not os.path.exists(f),(f,'is there');json.dump(dict(D,rows=v,mf=4),open(f,'w'))
    print('[t443] specs s443a .. g:',{k:[(x['meta']['wr'],len(x['meta'].get('wf',[])),x['n_end']) for x in v] for k,v in S.items()},f'prompt {p}, cap {M}; (token, state heads, KV units) going down',[(n,sum(len(g) for *_,g in e.get('v',[])),len(e.get('l',[]))) for n,e in T],flush=True);return S
# ---------------------------------------------------------------- the seven runs
def read():
    import numpy as np
    G={k:[json.loads(l) for l in open(f'{O}s443{k}.jsonl')] for k in 'abcdefg'};C={k:{} for k in G};bad=[]
    for k in G:
        was={}
        for _,q in json.load(open(f'{O}s443{k}.jsonl.c346.json')):
            for r,n in q['n'].items():
                if n<was.get(r,0): C[k]={a:v for a,v in C[k].items() if a[0]!=int(r)}      # another text in this slot: only the last one's records stay
                was[r]=n;C[k][int(r),n]={z:v[r] for z,v in q.items() if z!='n'}
    state=lambda z:z.startswith(('store','at','TT','ring','gates','cs'))
    def same(a,b,slots,only=None):
        """rows in the same slots of two runs: tokens, step records, sums over the stored bytes at the same lengths -> (equal, text)"""
        t=n=m=0;d=[]
        for s in slots:
            x,y=(G[k][s+(4 if k=='g' else 0)] for k in(a,b));assert x['rid']==y['rid'] and x['prompt_ids']==y['prompt_ids'];t+=len(x['gen'])
            for z in('gen','st'):
                if x[z]!=y[z]: d.append((z,'slot',s,'first at',next((i for i,(u,v) in enumerate(zip(x[z],y[z])) if u!=v),'length')))
            if len(x['gen'])<600: d.append(('a short text',s,len(x['gen'])))
            for q in sorted({n_ for s_,n_ in C[a] if s_==s}&{n_ for s_,n_ in C[b] if s_==s}):
                u,v=C[a][s,q],C[b][s,q];n+=1
                for z in {*u}&{*v}:
                    if state(z):
                        m+=1
                        if u[z]!=v[z]: d.append((z,'slot',s,'at',q))
                    elif u[z]!=v[z]: bad.append(('told',a,b,z,s,q))
        return not d and n>=5*len(slots) and m>0,f'{len(slots)} rows, {t} tokens with their log-probs, {m} sums over stored codes, scales, queues, slots at {n} lengths'+(f', DIFFERENT {len(d)}: {d[:4]}' if d else ', all equal')
    z=np.load(O+'s443a.jsonl.s159.npz')['arr'];cut=[int((z[2:,i]>len(G['a'][i]['prompt_ids'])).sum()) for i in range(4)];ok=True
    a,t=same('a','b',range(4));ok&=say(1,'wf = [] against an each row',a and min(cut)>0,f'{t}; state heads cut after the prompt\'s end a row {cut}');a,t=same('c','d',range(4));ok&=say(1,'wf = all 768 against a fill row',a,t)
    q=next((i for i,(u,v) in enumerate(zip(G['a'][0]['gen'],G['c'][0]['gen'])) if u!=v),None);e=next((i for i,(u,v) in enumerate(zip(G['a'][2]['gen'],G['e'][2]['gen'])) if u!=v),None);print(f'[t443] told: each and fill part at token {q}, each and mix at token {e} of a text: the rules do differ')
    R=[same('a','f',[0]),same('c','f',[1]),same('e','f',[2,3])];ok&=say(3,'each, fill, mix, mix in one batch against each run alone',all(r[0] for r in R),' | '.join(r[1] for r in R))
    a,t=same('f','g',range(4));ok&=say(4,'a text in a slot that held a mix (slots 0, 1, 2) or each (3) row against the same text in a fresh slot',a,t)
    Z={k:np.load(f'{O}s443{k}.jsonl.j107.npz') for k in 'ace'};n=d=0
    for i in range(4):
        p=int(Z['a']['plen'][i]);l=min(int(Z[k]['last'][i]) for k in Z)
        for k in 'ce': x,y=Z['a']['ledger'][i,p+1:l+1],Z[k]['ledger'][i,p+1:l+1];n+=len(x);d+=int((x!=y).sum())+int((x<=0).sum());d+=int((Z['a']['pw'][i,p+1:l+1]!=Z[k]['pw'][i,p+1:l+1]).sum())
    ok&=say(5,'ledger bytes and KV widths of fill and mix rows against the each row',d==0 and n>4000,f'{n} row-tokens, {d} differ')
    for k in 'bdefg':
        w=[l for l in open(f'{LG}s443{k}.log') if l.startswith('[w443] ')];s=np.load(f'{O}s443{k}.jsonl.s443.npz');g=int(s['writes_fill'])==9*int(s['folds'])+int(s['flushed'])+int(s['pending']) and s['seen'][1]==0 and s['folds_each']==0;ok&=g and len(w)==1;print(f'[t443] s443{k}: {w[-1].strip()[:420] if w else "NO [w443] LINE"}')
    for k in 'ace':
        t=json.loads([l for l in open(f'{LG}s443{k}.log') if l.startswith('[t346] ')][-1][7:]);c=[l for l in open(f'{LG}s443{k}.log') if l.startswith('[c346] cuts:')][-1];print(f"[t443] told, {dict(a='each',c='fill',e='mix')[k]} at 4 slots: {1/max(t['steps_per_s'],1e-9):.4f} s a step, state cuts {t['state_cuts_s']} s; {c.strip()[-45:]}")
    if bad: print('[t443] told, not the state:',len(bad),bad[:4])
    print('test443 read','PASS' if ok else 'FAIL');return ok
if __name__=='__main__' and sys.argv[1]=='specs': specs();sys.exit()
if __name__=='__main__' and sys.argv[1]=='read': sys.exit(not read())
# ---------------------------------------------------------------- unit
assert sys.argv[1]=='unit';_x=open(os.path.join(HERE,'test300.py')).read()
for _a,_b in(("_t = _t.replace('fuse207 as Z', 'fuse300 as Z')","_t = _t.replace('fuse207 as Z', 'fuse443 as Z').replace(\"'kern207')\", \"'kern207','kern443')\")"),("import fill300\n","import fill443 as fill300\n")): assert _x.count(_a)==1,('test300.py has changed',_a);_x=_x.replace(_a,_b)
if 'cpu' in sys.argv:      # test405.py's: the stand-in's store takes tiles only
    import torch,trishim190 as _T;_T.store=(lambda f:lambda p,v,mask=None:f(p,v if isinstance(v,_T.T) else _T.T(torch.tensor(v,dtype=p.b.dtype)),mask))(_T.store)
N443=__name__;__name__='test300_lib';exec(compile(_x[:_x.index("if __name__ == '__main__':")],os.path.join(HERE,'test300.py'),'exec'),globals());__name__=N443
import cut443,d371,d399;cut443.finder();BN.LAM=0.;d399.N['cut']=1;d399.on(Z);import cut346 as C6;d371.cuts()
NL,NW,HS=(1,30,[0,1,2,3]) if CPU else (3,36,list(range(H)));CUT=(11,20,29);RINGS=('fv','fvs','fg','fb','fn','ph','fc');FIRST={}
if CPU:      # the fit of a cut is a kernel (ref163): both ways of cutting get the same torch original
    def _fit(y,bits,w,group=32): o=_m.fit_codes(y,bits,w,group,None);return o[0],o[2],o[3][:,:,0],o[1]
    C6.RF_.fit_parts=_fit
def begin(rules,lists):
    m=len(rules);S,_=prepare(m,NL,rules,False);S.use();r=np.random.RandomState(11);low=[h for h in range(H) if h not in HS]
    for j,d in enumerate(S.d):
        for k,e in enumerate(d):
            for q in QNAMES: v=e[q].view(m,-1);v[:]=FIRST.setdefault((j,k,q),v[:1].clone())      # the stores of test300 are drawn by the number of rows: every run and row starts from the first one drawn
            for q in QNAMES[2:]: e[q].zero_()      # an empty queue, as at a prompt's end
    d170.TT[:]=37
    for j in range(NL):
        X.at[j][:]=torch.tensor(r.choice([0,0,2,3],H).astype(np.int8),device=dev)[None];X.at[j][:,low]=1;X.kq[j][:]=8      # cpu: heads in the A2 store, whose row mode stays -1, do nothing
        for i in range(m): fill300.gates(j,i)
    M_=X.fh[:,:NL];pick=lambda a:None if a.all() else tuple(np.nonzero(a)[0].tolist());X.any_fill,X.any_each=True,True;X.of=[pick(M_[:,j].any(0)) if lists else None for j in range(NL)];X.oe=[pick((~M_[:,j]).any(0)) if lists else None for j in range(NL)]
    wt=[[S.lay[j][k].wt.to(dev) for k in range(6)] for j in range(NL)];base=lambda k:types.SimpleNamespace(dev=dev,lay=[S.lay[j][k] for j in range(NL)],base=types.SimpleNamespace(_pd={(j,dev):(torch.as_tensor(S.lay[j][k].bits).to(dev),wt[j][k]) for j in range(NL)},plan=None,group=R.RP.GROUP))
    for q,o in enumerate(X.M): o.stub=base(q+2);o.F={j:(torch.zeros(S.lay[j][q+2].NA,device=dev),None) for j in range(NL)}
    ss=types.SimpleNamespace(dev=dev,lay=[S.lay[j][0] for j in range(NL)],base=base(0).base);X.eng=types.SimpleNamespace(state_store=ss);X.arr=np.full((6,m,24,H),-1);X.err=np.full((6,m,24,H),np.nan);X.kp=[];X.ev=0;X.n0=0;W.sw={}
    sl=types.SimpleNamespace(state=dict(S={j:S.d[j][0] for j in range(NL)}),items=[dict(_gen=[],x=dict(rid=str(i),meta={})) for i in range(m)],lens=[0]*m);C6.reset();Z.on();return S,sl
def marks(S):
    modes(S,torch.full((S.SS.shape[0],),2,device=dev))
    if CPU: [S.d[j][1]['mode'].fill_(-1) for j in range(NL)]
def steps_of(s):
    """{width: heads (layer * 32 + head)} that go one width down before write s: every second head, by what row 0 holds"""
    g={}
    if s in CUT:
        for j in range(NL):
            for h in HS:
                k=int(X.at[j][0,h])
                if (h//2+h+j+CUT.index(s))%2==0 and k!=5: g.setdefault({0:6,2:4,3:3,4:2}[k],[]).append(32*j+h)
    return g
def snap(S,o):
    m=S.SS.shape[0];return [dict(o=o[j].clone(),at=X.at[j].clone(),cs=torch.stack([c[...,0] for c in S.cs[j]],-1),fk=X.F[j]['fk'].view(m,8,Hk,128).clone(),**{q:X.F[j][q].clone() for q in RINGS},st=[{q:S.d[j][k][q].view(m,-1).clone() for q in QNAMES} for k in range(6)]) for j in range(NL)]
def run(rules,lists,together):
    S,sl=begin(rules,lists);m=len(rules);out=[];bad=[];cut=0;tl={};J=types.SimpleNamespace(bad=bad,nc={});tally=lambda n,e,ok=None:tl.__setitem__(n,tl.get(n,0)+1);n0=Z.N['launches']
    for s in range(NW):
        marks(S);g=steps_of(s)
        if g:
            G_=[(h,(w,[8]*len(h))) for w,h in sorted(g.items(),reverse=True)];cut+=sum(map(len,g.values()));sl.lens=[1000+s]*m
            if together: C6.convert(dict(S158=S158,J=J,V2=V2,tally=tally),X.eng,sl,[(i,G_) for i in range(m)],True)
            else: [S158.convert(X.eng,sl,i,q,1000+s,chk=True,tally=tally,bad=bad) for i in range(m) for q in G_]
            at=snap(S,[torch.zeros(1)]*NL) if s==CUT[0] else None;marks(S)
            if at: out.append(at)
        out.append(snap(S,step(S,[tuple(t.repeat(m,*[1]*(t.dim()-1)) for t in inputs(1,700+s*NL+j)) for j in range(NL)])))
    V2.U.pend.clear();return S,out,bad,cut,(Z.N['launches']-n0)//NW,tl
def differ(S,a,ra,b,rb,pick,why):
    """bytes that differ between row ra of snapshot a and row rb of b, at the heads pick [layers, 32]; -> (compared, differing)"""
    n=d=0
    def put(u,v,q,j):
        nonlocal n,d
        x=int((raw(u)!=raw(v)).sum());n+=raw(u).numel();d+=x
        if x: why.setdefault(q,(j,x))
    for j in range(NL):
        h=torch.tensor([q for q in HS if pick[j,q]],dtype=torch.long,device=dev);A_,B_=a[j],b[j]
        if not len(h): continue
        if A_['o'].dim()>1: put(A_['o'][ra][h],B_['o'][rb][h],'read',j)
        for q in('at','cs','fn','ph','fc'): put(A_[q][ra][h],B_[q][rb][h],q,j)
        f=X.fh_now[j][h.cpu().numpy()]
        for q in RINGS[:4]: put(A_[q][ra][:,h],B_[q][rb][:,h],q,j) if f.all() else None
        if f.all(): put(A_['fk'][ra][:,h//2],B_['fk'][rb][:,h//2],'fk',j)
        for k in range(6):
            L=S.lay[j][k]
            for x in h.tolist():
                _,co,ao,nb,na=L.heads[x];u,v=A_['st'][k],B_['st'][k];put(raw(u['codes'][ra])[co:co+nb],raw(v['codes'][rb])[co:co+nb],'codes',j);put(u['aux'][ra][ao:ao+na],v['aux'][rb][ao:ao+na],'scales',j)
            for q in QNAMES[2:]: put(A_['st'][k][q][ra].view(8,H,-1)[:,h],B_['st'][k][q][rb].view(8,H,-1)[:,h],q,j)
    return n,d
def split(S,a,ra,b,rf,re,mask,why):
    """row ra of a: its fill heads against row rf of b, the others against row re"""
    X.fh_now=mask[:NL];x=differ(S,a,ra,b,rf,mask[:NL],why);X.fh_now=mask[:NL]&False;y=differ(S,a,ra,b,re,~mask[:NL],why);return x[0]+y[0],x[1]+y[1]
def unit():
    t0=time.time();wa=masks()[0].reshape(24,32)
    if CPU: wa[0,:4]=[False,True,True,False]
    odd=np.zeros((24,32),bool);odd[:,1::2]=True;rules=['each','fill',wa]+([] if CPU else [odd,~wa]);S,A,bad,cut,la,_=run(rules,False,False);n=d=0;why={};fo=[int(sum(A[-1][j]['fc'][i].sum() for j in range(NL))) for i in range(len(rules))]
    for a in A:
        for i in range(2,len(rules)): x,y=split(S,a,i,a,1,0,rules[i],why);n+=x;d+=y
    X.fh_now=wa[:NL]&False;_,c=differ(S,A[-1],0,A[-1],1,np.ones((NL,32),bool),{});ok=say(2,'one stored state, one input, all rows: fill heads of mixed rows = the fill row, the others = the each row',d==0 and not bad and min(fo[1:])>0 and fo[0]==0 and cut>0 and c>0,f'{NW} writes, {len(A)} looks, {len(rules)-2} mixed rows, heads a layer {len(HS)}, folds a row {fo}, heads cut a row {cut}, {n} bytes compared, {d} differ {why or ""} {bad[:3] or ""}; control, each against fill row {c} bytes differ')
    t1=time.time();Sb,B_,bad,cut,lb,tl=run([wa]*(1 if CPU else 2),True,True);n=d=0;why={}
    for a,b in zip(A,B_):
        for i in range(len(B_[0][0]['fn'])): x,y=split(S,b,i,a,2,2,wa,why);n+=x;d+=y
    k=sum(v for q,v in tl.items() if 'old functions' in q);ok&=say(2,'the mixed row alone, programs only for the heads of each rule, width cuts made together, against the same row above',d==0 and not bad and k>0 and len(A)==len(B_),f'{n} bytes, {d} differ {why or ""} {bad[:3] or ""}; cuts held against the old functions {k}; launches a token of {NL} layers {lb} against {la} for all heads');print(f'[t443] unit {t1-t0:.0f} + {time.time()-t1:.0f} s',flush=True);return ok
def speed443(m=100,reps=900):
    ms,la={},{};wa,wb=(x.reshape(24,32) for x in masks())
    for name,rule in(('each','each'),('fill','fill'),('mix, half of the heads fill',wa),('mix, all but a tenth fill',wb)):
        A,_=prepare(m,1,[rule]*m,True);M_=X.fh[0,0];X.any_fill=name!='each';X.any_each=name!='fill';pick=lambda a:None if a.all() else tuple(np.nonzero(a)[0].tolist());X.of,X.oe=[pick(M_)],[pick(~M_)]
        modes(A,torch.full((m,),2,device=dev));inp=inputs(m,1);o=z(m*H,128,t=torch.bfloat16);A.use();Z.on();L,d=A.lay[0][0],A.d[0][0];f=lambda:S158.step183(GS,None,0,*inp,o,L,d,A.SS,True,m,H,Hk,128,128,8,4,{},PER);n0=Z.N['launches'];f();la[name]=Z.N['launches']-n0;f();torch.cuda.synchronize();gr=torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): f()
        for _ in range(9): gr.replay()
        torch.cuda.synchronize();t=time.time()
        for _ in range(reps): gr.replay()
        torch.cuda.synchronize();ms[name]=24*1000*(time.time()-t)/reps;del gr;Z.off()
    s=max(ms['each'],ms['fill']);q=max(v for k,v in ms.items() if k[:3]=='mix');return say(6,f'state write a token at {m} rows in a CUDA graph, 24 x one layer, heads over 8 6 4 3 2 bit',q<=1.3*s,', '.join(f'{k} {v:.1f} ms ({la[k]} launches a layer)' for k,v in ms.items())+f'; slowest mix / slower rule {q/s:.2f}')
if __name__=='__main__':
    ok=unit()
    if not CPU: ok&=speed443()
    print('test443 unit','PASS' if ok else 'FAIL');sys.exit(not ok)
