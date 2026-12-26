"""probe136.py: step 136. Do the state heads whose forgetting helps hold SUPERSEDED values? Exact FP32 state, forward only, no codec.
Scene = six facts 'House h: pet = v.' | filler | one line for slot A, one for slot B | filler | a question whose last token is '='. Slots A and B are two neighbouring facts of the list.
Every scene is written four times: replaced slot (A or B) x asked slot (A or B). Slot replaced: 'No, House h is wrong. House h: pet = w.'; the other: 'Yes, House h is right. House h: pet is fine.' (same number of tokens; neither names the old value).
So over a scene the SAME word at the SAME place, exchanged for the SAME other word, is once the replaced value (S) and once the still valid one (N): place, age and word frequency cancel.
Rows per text: base, self (= base), A1, A2, B1, B2 (slot A / B holds another word 1 / 2).
modes: texts (CPU, tokenizer) | unit (CPU: scan and read on made-up data) | run OUT.npz [N scenes per gap] (one GPU) | read NPZ (numpy only)"""
import sys,os,json,time,numpy as np
A=next(p for p in('/SSD/actquant_rloop/','/data-store1/leesangjun/SSD/SJ/actquant_rloop/') if os.path.isdir(p+'E-0194'));TX=A+'E-0194/texts136.json';W=32;ROW=['base','self','A1','A2','B1','B2'];NR=len(ROW)
POOL=dict(pet='dog cat horse rabbit bird fish mouse snake turtle goat sheep pig cow duck fox wolf bear lion tiger',drink='tea coffee milk juice water beer wine soda cocoa rum whiskey vodka cider gin lemonade',color='red blue green white black yellow purple orange brown pink gray gold silver',job='doctor teacher lawyer nurse pilot farmer baker painter singer driver writer engineer chef soldier judge',fruit='apple banana cherry grape lemon mango peach pear plum melon orange kiwi lime berry coconut')
FILL=['Let me add {a} and {b} first, that gives {s}.','Then I take {a} away from {s} and {b} is left.','Wait, is {a} plus {b} really {s}? Yes, it is.','I should go on step by step here.','The next clue does not say anything new.','Hmm, let me read the text once more.','There are {a} pages and I am on page {b}.','This part has nothing to do with the list.','So the total is {s}, which is more than {a}.','Let me count again: {a}, then {b}, then {s}.','I think this step is done.','Okay, on to the next line of the text.','The order of the lines does not matter for this.','If I start with {a} and add {b}, I end with {s}.','That was easy, but I want to be careful.','It took {a} minutes, and the rest took {b} minutes.','Let me keep going and not stop here.','A quick check of the sum: {a} and {b} make {s}.','Nothing has to be changed because of this.','The last clue is long, so I read it in two parts.']
def twin(t,r):
    """token ids of row r of text t"""
    x=list(t['ids'])
    if r[0] in 'AB': x[t['pos'][r[0]]]=t['alt'][r[0]][int(r[1])-1]
    return x
def texts(n=32,gaps=(300,1500)):
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');enc=lambda s:T(s,add_special_tokens=False).input_ids;one=lambda w:enc(' '+w);P={c:[w for w in ws.split() if len(one(w))==1] for c,ws in POOL.items()};print('one-token words',{c:len(w) for c,w in P.items()});assert min(map(len,P.values()))>=12
    head=T.apply_chat_template([{'role':'user','content':'There are six houses. Keep a list with one entry for each house while you think. Correct an entry when it turns out to be wrong. In the end I ask for one entry of the list.'}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    rg=np.random.default_rng(136);R=[];sc=0
    for gap in gaps:
        for i in range(n):
            c=list(P)[i%len(P)];w=[P[c][j] for j in rg.permutation(len(P[c]))[:12]];hs=(rg.permutation(6)+1).tolist();a=i%5;b=a+1;val,new,alt=w[:6],dict(A=w[6],B=w[7]),dict(A=w[8:10],B=w[10:12]);slot=dict(A=a,B=b)  # list places a, a+1
            def fill(k):
                o=[];m=0;last=-1
                while m<k:
                    j=int(rg.integers(len(FILL)));
                    if j==last: continue
                    last=j;x,y=(int(v) for v in rg.integers(11,49,2));o.append(FILL[j].format(a=x,b=y,s=x+y));m=len(enc(' '.join(o)))
                return ' '.join(o)
            f1,f2=fill(gap//2-20),fill(gap//2-20)
            def build(rep,ask,v):
                fact=''.join(f'House {h}: {c} = {x}.\n' for h,x in zip(hs,v));u=lambda s:f'No, House {hs[slot[s]]} is wrong. House {hs[slot[s]]}: {c} = {new[s]}.\n' if s==rep else f'Yes, House {hs[slot[s]]} is right. House {hs[slot[s]]}: {c} is fine.\n';h=hs[slot[ask]]
                pre=head+'Let me write the list.\n'+fact;return pre,pre+f1+'\n'+u('A')+u('B')+f2+f'\nNow I need House {h} only. After all changes above, what does the list say for House {h} now? I write this entry down again.\nHouse {h}: {c} ='
            L=set()
            for rep in 'AB':
                for ask in 'AB':
                    pre,s=build(rep,ask,val);ids=enc(s);fe=len(enc(pre))-1;assert enc(pre)==ids[:fe+1];cur=new[rep] if ask==rep else val[slot[ask]];t=dict(scene=sc,gap=gap,cat=c,rep=rep,ask=ask,ids=ids,fe=fe,cur=one(cur)[0],old=one(val[slot[ask]])[0],pos={},alt={x:[one(y)[0] for y in alt[x]] for x in 'AB'},text=s)
                    for x in 'AB':
                        for k in(0,1):  # the twin is built as a string and encoded again: exactly one token may differ, the word in the fact
                            v=list(val);v[slot[x]]=alt[x][k];y=enc(build(rep,ask,v)[1]);assert len(y)==len(ids);d=[p for p in range(len(ids)) if y[p]!=ids[p]];assert len(d)==1 and d[0]<=fe and ids[d[0]]==one(val[slot[x]])[0] and y[d[0]]==t['alt'][x][k];assert t['pos'].setdefault(x,d[0])==d[0];assert twin(t,x+str(k+1))==y
                        z=[one(q)[0] for q in(val[slot[x]],*alt[x])];assert [ids.count(q) for q in z]==[1,0,0]  # the old value stands once, the other words nowhere
                    assert len(enc(s[-600:]))>W;assert ids.count(t['cur'])==1;assert enc(s+' '+cur)==ids+[t['cur']];L.add((len(ids),t['pos']['A'],t['pos']['B'],fe));R.append(t)
            assert len(L)==1;Q=[r['ids'] for r in R[-4:]]  # AA AB BA BB: all four versions have the same length and places
            nd=[sum(x!=y for x,y in zip(Q[0],Q[k])) for k in(1,2)];qa=min(p for p in range(len(Q[0])) if Q[0][p]!=Q[1][p]);ln=len(Q[0]);assert nd[0]==3 and qa>R[-1]['pos']['B'];R[-1]['chk']=(ln-qa,nd[1]);sc+=1
    json.dump(R,open(TX,'w'))
    for g in gaps:
        q=[t for t in R if t['gap']==g];f=lambda v:(min(v),round(float(np.mean(v)),1),max(v));print('gap',g,'| scenes',len(q)//4,'texts',len(q),'rows',len(q)*NR,'| tokens min mean max',f([len(t['ids']) for t in q]),'| old value to question',f([len(t['ids'])-t['pos']['A'] for t in q]),'| tokens from the first word that names the asked house',f([t['chk'][0] for t in q if 'chk' in t]),'| differing tokens between the two replaced-slot versions',f([t['chk'][1] for t in q if 'chk' in t]))
    k={x:sorted(t['pos'][x if y=='S' else 'AB'[x=='A']] for t in R) for x in 'A' for y in 'S'};S,N=[t['pos'][t['rep']] for t in R],[t['pos']['BA'['AB'.index(t['rep'])]] for t in R];wd=lambda f:sorted(t['ids'][t['pos'][f(t)]] for t in R)
    assert sorted(S)==sorted(N) and wd(lambda t:t['rep'])==wd(lambda t:'BA'['AB'.index(t['rep'])]);print('S and N: same places and same words over the texts, mean place',np.mean(S),np.mean(N));print('---- text 0 (from the facts on)\n'+R[0]['text'][len(head):]);print('ok',TX,len(R))
def scan(q,k,v,g,be,L,fe):
    """exact scan, rows in groups of NR = 6 (row 0 of each group is the base). q k v [T, B*32, 128], g be [T, B*32]; L, fe [groups] = length, index of the last token of the facts.
    Returns o, and in the last W tokens of each group: f = base's query on this row's state; h = base's query on what is LEFT in the state of the difference that stood there at fe, under the base's own later decay and overwriting (no later write differs)"""
    import torch
    T,n,K=q.shape;V=v.shape[-1];dev=q.device;H=n//(NR*len(L));S=torch.zeros(n,K,V,device=dev,dtype=q.dtype);D=torch.zeros_like(S);o=torch.empty_like(v);bi=(torch.arange(n,device=dev).reshape(len(L),NR,H)[:,:1].expand(-1,NR,-1)).reshape(-1);f=torch.zeros(W,n,V,device=dev,dtype=q.dtype);h=torch.zeros_like(f);w0=min(L)-W;f0=min(fe);sl=[slice(i*NR*H,(i+1)*NR*H) for i in range(len(L))]
    for t in range(T):
        kt,gt,bt=k[t],g[t][:,None],be[t][:,None]
        if t>f0: kb=kt[bi];D.sub_((bt[bi]*kb)[...,None]*(kb[:,None]@D)).mul_(gt[bi][...,None])
        kS=(kt[:,None]@S)[:,0];S.mul_(gt[...,None]).baddbmm_(kt[...,None],(bt*(v[t]-gt*kS))[:,None]);o[t]=(q[t][:,None]@S)[:,0]
        for i,e in enumerate(fe):
            if t==e: D[sl[i]]=S[sl[i]]-S[bi[sl[i]]]
        if t>=w0:
            qb=q[t][bi][:,None];a,b=(qb@S)[:,0],(qb@D)[:,0]
            for i,l in enumerate(L):
                if l-W<=t<l: f[t-l+W,sl[i]]=a[sl[i]];h[t-l+W,sl[i]]=b[sl[i]]
    return o,f,h,bi
def sq(o,f,h,bi,L):
    """squared sizes [5, B, 32]: base readout and change over the last W tokens; order: base, change, base last, change last, change with the base's query, left over from the facts"""
    import torch
    n=o.shape[1];m=n//len(L);x=torch.cat([o[l-W:l,i*m:(i+1)*m] for i,l in enumerate(L)],1);b=x[:,bi];s=lambda z:z.pow(2).sum((0,2));return torch.stack([s(b),s(x-b),s(b[-1:]),s((x-b)[-1:]),s(f-b),s(h)]).reshape(6,-1,32)
def run(out,n):
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import torch,grad194 as G
    X=json.load(open(TX));gs=sorted({t['gap'] for t in X});X=[t for g in gs for t in [t for t in X if t['gap']==g][:4*n]];m=G.load();CUR={};Z={}
    class Sc:
        @staticmethod
        def apply(q,k,v,g,be,co): o,f,h,bi=scan(q,k,v,g,be,CUR['L'],CUR['fe']);Z[int(co[0,0])]=sq(o,f,h,bi,CUR['L']).cpu().numpy();return o
    G.Scan=Sc;BT=int(os.environ.get('BT',90000));bat=[];O=[];AM=[];LP=[]
    for g in gs:
        q=sorted([X[i:i+4] for i in range(0,len(X),4) if X[i]['gap']==g],key=lambda s:len(s[0]['ids']));c=max(1,min(4,BT//(4*NR*len(q[-1][0]['ids']))));bat+=[sum(q[i:i+c],[]) for i in range(0,len(q),c)]
    @torch.no_grad()
    def go(ids,B):
        for j in range(24): G.CO[j]=torch.full((3,B,32),float(j),device=G.dev)
        I=torch.zeros(B,max(map(len,ids)),dtype=torch.long)
        for r,x in enumerate(ids): I[r,:len(x)]=torch.tensor(x)
        h=m.model(inputs_embeds=m.model.embed_tokens(I.to(G.dev)),use_cache=False).last_hidden_state;return torch.log_softmax(m.lm_head(torch.stack([h[r,len(x)-1] for r,x in enumerate(ids)])).float(),-1)
    t1=time.time()
    for i,b in enumerate(bat):
        t0=time.time();CUR.update(L=[len(t['ids']) for t in b],fe=[t['fe'] for t in b]);ids=[twin(t,r) for t in b for r in ROW];Z.clear();lp=go(ids,len(ids));assert len(Z)==24
        z=np.stack([Z[j] for j in range(24)],2);assert np.isfinite(z).all();O.append(z.reshape(6,len(b),NR,24,32).transpose(1,2,0,3,4));AM.append(lp.argmax(-1).reshape(len(b),NR).cpu().numpy());LP.append(np.stack([lp[r*NR:(r+1)*NR,t['cur']].cpu().numpy() for r,t in enumerate(b)]))
        a=O[-1];print(f'batch {i+1}/{len(bat)} rows {len(ids)} tokens {max(CUR["L"])} {time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB | base gives the current value {np.mean([AM[-1][r,0]==t["cur"] for r,t in enumerate(b)]):.2f} | change / readout, median head: self {np.median(np.sqrt(a[:,1,1]/a[:,1,0])):.1e} exchanged {np.median(np.sqrt(a[:,2:,1]/a[:,2:,0])):.1e}',flush=True)
        if i==0:  # the scan above against the model's own forward, one short text
            x=ids[:1];L=[y.linear_attn for y in m.model.layers if hasattr(getattr(y,'linear_attn',None),'_o')];assert len(L)==24;F=[y.forward for y in L]
            for y in L: y.forward=y._o
            s=go(x,1)[0]
            for y,f in zip(L,F): y.forward=f
            d=float((s-lp[0]).abs()[s>-12].max());ok=d<.05 and int(s.argmax())==int(lp[0].argmax());print(f'against the unchanged model: largest log-probability difference {d:.1e}','PASS' if ok else 'FAIL',flush=True);assert ok
    T=sum(bat,[]);K=('scene','gap','rep','ask','cur');np.savez_compressed(out,z=np.concatenate(O).astype(np.float32),argmax=np.concatenate(AM),lp=np.concatenate(LP),alt=[[t['alt'][x][k] for x in 'AB' for k in(0,1)] for t in T],**{k:np.array([t[k] for t in T]) for k in K});print(f'ok {out} texts {len(T)} {time.time()-t1:.0f} s')
def sets():
    """the 22 (L22), the 16 and the 56 (mk92.py, same formula), memory in writes; band = 8 layers (step 68)"""
    C=A+'E-0191/out/coef/';l=np.load;b=l(C+'L22_lin.npz')['a']<-.01;d,h=(l(C+n+'_lin.npz')['a'] for n in('D0r','H0r'));m=np.minimum(l(C+'RES16.npz')['mem'],16384);f=lambda a:1-np.exp(np.minimum(a,0)*m);S={'22':b,'16':f(h)-f(d)>.5,'56':f(d)-f(h)>.5};assert [int(x.sum()) for x in S.values()]==[22,16,56];S={k:np.flatnonzero(x) for k,x in S.items()}
    free=np.setdiff1d(np.arange(768),np.concatenate(list(S.values())));lm=np.log(m.ravel());band=np.arange(768)//256;K={}
    for k,x in S.items():
        left=set(free.tolist());c={}
        for i in sorted(x,key=lambda i:-lm[i]):  # longest memory first (fewest neighbours); a control is used once per set
            q=sorted((j for j in left if band[j]==band[i]),key=lambda j:abs(lm[j]-lm[i]))[:3];assert len(q)==3;left-=set(q);c[i]=q
        K[k]=np.array([c[i] for i in x])
    return S,K,np.exp(lm)
rank=lambda x:np.argsort(np.argsort(x)).astype(float)
def read(z,quiet=False):
    say=(lambda *a:None) if quiet else print;S,K,mem=sets();r=z['z'].astype(float).reshape(len(z['z']),NR,6,768);n=len(r);ri=(z['rep']=='B').astype(int);t=np.arange(n);sp=lambda a,b:float(np.corrcoef(rank(a),rank(b))[0,1])
    def lr(num,den):
        """log relative change per text: [word 1 / 2][S, N][text, head]"""
        x=.5*np.log(np.maximum(r[:,:,num],1e-30)/np.maximum(r[:,:,den],1e-30));return [[x[t,2+2*ri+k],x[t,2+2*(1-ri)+k]] for k in(0,1)]
    X=lr(1,0);dl=[a-b for a,b in X];s1,s2=(d.mean(0) for d in dl);cur=z['cur'];hit=z['argmax']==cur[:,None];acc=hit[:,0].mean();asks=z['rep']==z['ask']
    se=np.median(np.sqrt(r[:,1,1]/np.maximum(r[:,1,0],1e-30)),0);lo=np.exp(np.minimum(np.median(X[0][0],0),np.median(X[0][1],0)));used=np.unique(np.concatenate([np.r_[S[k],K[k].ravel()] for k in S]));c1,c2,c3=acc>=.9,bool((se[used]<.01*lo[used]).all()),sp(s1,s2)>=.7
    say(f'texts {n}, scenes {len(set(z["scene"].tolist()))}');say(f'check 1 current value given {acc:.3f} (replaced slot asked {hit[asks,0].mean():.3f}, valid slot asked {hit[~asks,0].mean():.3f}; by gap',{int(g):round(float(hit[z["gap"]==g,0].mean()),3) for g in np.unique(z['gap'])},')','PASS' if c1 else 'FAIL')
    al=z['alt'];say(f'   told, not a check: replaced slot asked and its OLD value exchanged: still the current value {np.mean([hit[i,2+2*ri[i]+k] for i in t[asks] for k in(0,1)]):.3f}; valid slot asked and exchanged: the new word given {np.mean([z["argmax"][i,2+2*(1-ri[i])+k]==al[i,2*(1-ri[i])+k] for i in t[~asks] for k in(0,1)]):.3f}')
    say(f'check 2 self exchange: median head {np.median(se):.1e}, largest {se.max():.1e} of the readout; under 1 % of the exchange effect in {np.mean(se<.01*lo):.3f} of 768 heads, in all set and control heads:','PASS' if c2 else 'FAIL');say(f'check 3 order of heads, word 1 against word 2: Spearman {sp(s1,s2):.2f}','PASS' if c3 else 'FAIL',f'| half of the scenes against the other half {sp(dl[0][z["scene"]%2==0].mean(0),dl[0][z["scene"]%2==1].mean(0)):.2f}')
    def cmp(s,k):
        d=s[S[k]]-s[K[k]].mean(1);j=np.random.default_rng(0).integers(0,len(d),(10000,len(d)));return d.mean(),*np.percentile(d[j].mean(1),[2.5,97.5])
    def line(nm,s): say(f'{nm:42}','all 768 %+.3f'%s.mean(),*(f'| {k}: s {s[S[k]].mean():+.3f} controls {s[K[k]].mean():+.3f} diff {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]' for k in S for c in [cmp(s,k)]))
    say('memory in writes, median, set / controls',{k:(round(float(np.median(mem[S[k]]))),round(float(np.median(mem[K[k]])))) for k in S},'| largest log mismatch',{k:round(float(np.abs(np.log(mem[S[k]])[:,None]-np.log(mem[K[k]])).max()),2) for k in S})
    line('FROZEN s = mean log S - mean log N, word 1',s1);say('-- told only, no verdict:');line('word 2',s2)
    for g in np.unique(z['gap']): line(f'gap {g}',dl[0][z['gap']==g].mean(0))
    line('the replaced slot is asked',dl[0][asks].mean(0));line('the valid slot is asked',dl[0][~asks].mean(0));line('log S alone',X[0][0].mean(0));line('log N alone',X[0][1].mean(0))
    for nm,a,b in(('last token only',3,2),("base's query on the changed state",4,0),('what is left of the fact itself',5,0)): line(nm,np.subtract(*lr(a,b)[0]).mean(0))
    u=[k for k in S['22'] if k not in S['16']];say('the 6 brake heads outside the 16:',{(int(k)//32,int(k)%32):round(float(s1[k]),3) for k in u});say('the 16:',{(int(k)//32,int(k)%32):round(float(s1[k]),3) for k in S['16']})
    a,b,c=(cmp(s1,k) for k in('22','16','56'));v='NOT' if a[0]<=0 or b[0]<=0 else 'SUPERSEDED' if a[1]>0 and b[1]>0 and c[0]<=0 else 'OPEN';ok=c1 and c2 and c3
    say('FROZEN RULE:',v if ok else f'NO READING, a check of the probe failed (the rule alone would say {v})','| the 56 above their controls:',f'point {c[0]>0}, interval {c[1]>0}');return v,ok
def unit():
    import torch;torch.manual_seed(0);torch.set_default_dtype(torch.float64);R=torch.randn;T,B,H,K=90,2*NR,32,16;L=[90,84];fe=[20,17];y=lambda *s:R(T,2,1,H,*s).expand(T,2,NR,H,*s).reshape(T,B*H,*s).clone()
    k=y(K);k/=k.norm(dim=-1,keepdim=True);q,v=y(K),y(K);g,be=.9+.1*torch.sigmoid(y()),torch.sigmoid(y());M=B*H;tw=torch.arange(M)//H%NR>=2;v[10,tw]+=R(int(tw.sum()),K);k[12,tw]=torch.nn.functional.normalize(R(int(tw.sum()),K),dim=-1);o,f,h,bi=scan(q,k,v,g,be,L,fe)
    S=torch.zeros(M,K,K);o2=[]
    for t in range(T): S=g[t][:,None,None]*S;S=S+(be[t][:,None]*k[t])[...,None]*(v[t]-(k[t][:,None]@S)[:,0])[:,None];o2.append((q[t][:,None]@S)[:,0])
    e=float((o-torch.stack(o2)).abs().max());m=NR*H;x=torch.cat([o[l-W:l,i*m:(i+1)*m] for i,l in enumerate(L)],1);d=x-x[:,bi];e2,e3=float((d-h).abs().max()),float((f-x).abs().max());print('scan against a plain loop',e,'| left-over part against the true difference (inputs differ only before fe)',e2,'| base query on the state',e3,'| size',float(d.abs().max()));assert max(e,e2,e3)<1e-12<1e-6<float(d.abs().max())
    z=sq(o,f,h,bi,L);assert z.shape==(6,B,32) and float(z[1].reshape(2,NR,-1)[:,:2].max())==0 and torch.allclose(z[1],z[5]) and torch.allclose(z[1],z[4])
    S,K_,mem=sets();print('controls: one use per set, same band, outside the sets');al=np.concatenate(list(S.values()));assert all(len(set(c.ravel()))==c.size and (c//256==S[k][:,None]//256).all() and not np.isin(c,al).any() for k,c in K_.items())
    def fake(e22,e56,acc=1.,noise=.02,sd=0):
        rg=np.random.default_rng(sd);n=256;s=np.repeat(np.arange(64),4);rep=np.tile(list('AABB'),64);ask=np.tile(list('ABAB'),64);hs=rg.normal(0,.05,768);hs[S['22']]+=e22;hs[S['56']]+=e56;sc=np.exp(rg.normal(0,2,768));z=np.zeros((n,NR,6,768));b=(sc*np.exp(rg.normal(0,.2,(n,768))))**2;z[:,:,0]=z[:,:,2]=b[:,None];place=np.array([.7,-.7])  # slot effect, must cancel
        for x in(0,1):
            for w in(0,1): l=-3+place[x]+rg.normal(0,.3,(n,1))+rg.normal(0,noise*10,(n,768))+hs*(rep=='AB'[x])[:,None];z[:,2+2*x+w,1]=z[:,2+2*x+w,3]=z[:,2+2*x+w,4]=z[:,2+2*x+w,5]=b*np.exp(2*l)
        cur=np.full(n,7);am=np.where(rg.random((n,1))<acc,7,8).repeat(NR,1);return dict(z=z.reshape(n,NR,6,24,32),scene=s,gap=np.where(s<32,300,1500),rep=rep,ask=ask,cur=cur,argmax=am,alt=np.full((n,4),9))
    for nm,a,want in(('planted +.3 in the 22',(.3,0-.02),('SUPERSEDED',True)),('planted -.3 in the 22',(-.3,0),('NOT',True)),('planted +.3 in the 22 and the 56',(.3,.3),('OPEN',True)),('planted, model wrong in 30 %',(.3,-.02,.7),('SUPERSEDED',False))): r=read(fake(*a),nm!='planted +.3 in the 22');print(nm,r,'PASS' if r==want else 'FAIL');assert r==want
    print('unit ok')
if __name__=='__main__':
    m=sys.argv[1]
    if m=='run': run(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 10**6)
    elif m=='read': read(dict(np.load(sys.argv[2])))
    else: dict(texts=texts,unit=unit)[m]()
