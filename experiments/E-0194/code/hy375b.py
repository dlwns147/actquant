"""hy375b.py = hy375.py with more noise sets than couples at work, and a couple starts only when a set is free (r4982). Nothing else changed.
hy375.py run SPEC (container, one card): answers FORKED from one shared text (owed 33). LAST LINE '[hy375] DONE'. Model, codecs, KV codes, rotations, prompt pass, the one-token step and the index lists of the folds ARE hy372.py's / hy363q.py's (imported, unedited); new here: sampling, forks, coupled draws, rows that come and go.
WHY    step 328 compared SP and G2 on texts that batch arithmetic had parted (median token 1,221) long before the plans differed (5,894): it measured redraws
SPEC   E-0191/specs/SPEC.json {model, stop: [ids], samp: {temperature, top_p}, K, dup, check, rows: [{id, group (seed of the KV signs), prompt_ids, seed, fork, max, plan: {ARM: {state, kv, ev, reach}}, gen (optional: a GIVEN text; nothing is sampled, its log p is taken)}]}
       The plans of all ARMs of a row are the same before `fork`, the token at whose start the first unlike STATE cut stands. A state cut stands at 9 f - 1 (the fold that takes it), so every fork is 8 modulo 9
PHASE 1  one trunk a row under the common plan, from the prompt to `fork`: a batch of trunks, all starting at token 0. A trunk that ends before its fork is an answer all arms share. Else its exact store goes to the host: state, waiting inputs of the convolution, logits, the coded K, V in BF16 and the last 256 K, V in FP32
PHASE 2  for couple c < K the rows ARM .. and (c < dup) a second row of the FIRST arm, name + ' : all from that one store, admitted together, always in one batch. A couple comes in as soon as enough rows are free: batch and buffers stay, only free rows are written, so rows in work are not touched. When the columns run out all rows are moved left together by a multiple of 256
DRAWS  tokens: one uniform number for (row, couple, token place), the same in every arm, by inverse CDF inside the top-p set, as eng322c.draw. Rounding: for (row, couple, fold) one generator gives [layer, head, V, N] uniform numbers, the same in every arm whatever its widths; nothing depends on the batch or on the row's place. So ARM' differs from ARM by its row only
ENDS   stop token | full = `reach`, memory full with everything at its lowest width | max. Looked at once in 9 tokens; what a row wrote beyond its end is cut off
OUT    E-0194/b/SPEC.jsonl, a line a finished text: id, couple (-1 = trunk), arm, fork, reach, max, n, reason (fork | eos | full | max), ended, tokens (the WHOLE answer, trunk included), lp (nats, temperature 1, of the tokens from the fork on), dr (GIVEN text only: what this row would have drawn). And a line a couple: kind 'couple', first = {ARM: first token unlike the first arm's, null = none}
       Run again: what is on file is skipped; a trunk on file is read again as a given text (same tokens, its store within rounding)
CHECK  spec check = n: before all, the loop with NOTHING compressed on row 0, n sampled tokens, against the model's own whole forward pass of the same tokens; yardstick = the model's own code token by token. KL a token must be <= 2 x yardstick + 1e-5 or the run stops
MODES  HY_MODE=graph | fast as hy372.py; HY_ROWS = rows of a batch (default: what fits)"""
import json,os,sys,time,zlib,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import hy372 as N;from hy363q import SEG,P9,Rot,scode
H=N.H;g=N.g;A_=N.A_;RING=N.RING;PH=P9-1
class Row: pass
def draw(lg,u,samp):
    """eng322c.draw, left on the card"""
    p,i=(lg/samp['temperature']).softmax(-1).sort(-1,descending=True);c=p.double().cumsum(-1);k=((c-p)<samp.get('top_p',1.)).sum(-1).clamp_min(1);z=c.gather(-1,k[:,None]-1);j=torch.minimum((c<=u[:,None]*z).sum(-1),k-1);return i.gather(-1,j[:,None])[:,0]
def unif(seed,n): return torch.rand(n,generator=torch.Generator().manual_seed(int(seed)),dtype=torch.float64)
def dims(): m,a=g.M[0],g.A[0];return len(g.M),len(g.A),m.num_heads,m.ssm_state_size,m.head_dim,a.k_proj.out_features//a.head_dim,a.head_dim
def rowbytes(C): L,A,h,n,V,hk,D=dims();return 2*A*hk*D*(C*6+4*RING)+L*h*n*V*4
def fit(C,share):
    """rows that fit; share = rows that read one block of draws"""
    if N.DEV!='cuda': return 6
    L,A,h,n,V,hk,D=dims();free=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()-10*2**30;return max(share,int(free/(rowbytes(C)+L*h*n*V*4/share)))
# ---------------------------------------------------------------- a batch: buffers, rows in and out
def alloc(b,C,T,G,vocab,conv):
    L,A,h,n,V,hk,D=dims();d=N.DEV;z=lambda *a,t=torch.float32:torch.zeros(a,dtype=t,device=d);g.b,g.C,g.T=b,C,T
    g.X,g.R,g.E=z(2,A,b,hk,C,D),z(2,A,b,hk,C,D,t=torch.bfloat16),z(2,A,b,hk,RING,D);g.S=z(L,b,h,V,n).transpose(-1,-2);g.HB=np.full((L,b,h),16,np.int64);g.HK=np.full((2,A,b,hk),16,np.int64);g.KB=torch.full((2,A,b,hk),16,device=d);g.W=z(2,L,b,h,1,t=torch.uint8);g.WF=None
    g.wq=[np.full(b,-1)]*2;g.nx=np.zeros(b,bool);g.i8=False;g.amp=g.HR=None;g.op=np.zeros(b,bool);g.hbase=np.arange(b);g.safe=g.draw=False;g.mask=True;g.md=os.environ.get('HY_MODE','graph');g.bk=int(os.environ.get('HY_BUCKET','512'));g.chunk=2**28;g.dirty=True;g.fold=False
    g.c=N.Conv();g.c.st={j:z(b,*y.shape[1:],t=y.dtype) for j,y in conv.items()};g.lg=z(b,vocab);g.GEN=z(b,T,t=torch.long);g.LP=z(b,T);g.DR=z(b,T,t=torch.long);g.FG=torch.full((b,T),-1,device=d);g.U=z(b,T,t=torch.float64);g.tr=z(b,1,t=torch.long);g.pos=z(b,1,t=torch.long);g.end=torch.full((b,),-1,device=d);g.tok=z(b,1,t=torch.long)
    g.MH=torch.full((b*hk,1,C),-torch.inf,device=d);g.rt=z(2*A*b,D,D);g.UU=z(G,L*h,V,n);g.gen=torch.Generator(d);g.grp=np.zeros(b,np.int64);g.key={};g.rows=[None]*b;g.tx=g.rows;g.n=0;g.col=torch.tensor([0],device=d)
def drop():
    for k in('X','R','E','S','c','lg','GEN','LP','DR','FG','U','MH','rt','UU','W','KB','pl','tr','pos','end','tok','rows','tx'): setattr(g,k,None)
    if N.DEV=='cuda': torch.cuda.empty_cache()
def enter(i,y,n,t,gi,key):
    """row i is text y: n tokens cached (t of them its own), flush right; draws of block gi, named key"""
    hk=g.X.shape[3];y.i,y.s,y.t,y.o=i,slice(i,i+1),t,g.n-n;assert y.o>=0 and n==y.P+t;g.rows[i]=y;g.grp[i]=gi;g.key[gi]=key;g.rt.view(2,-1,g.b,*g.rt.shape[1:])[:,:,i]=torch.stack([torch.stack([r.M[k] for r in y.rot]) for k in(0,1)])
    g.MH[i*hk:i*hk+hk]=-torch.inf;g.MH[i*hk:i*hk+hk,:,y.o:g.n]=0.;g.pos[i]=n;g.tr[i]=t;g.end[i]=-1;g.FG[i]=-1;g.U[i,:len(y.u)]=y.u.to(N.DEV)
    if y.gen is not None: v=y.gen[:g.T];g.FG[i,:len(v)]=torch.tensor(v,device=N.DEV)
def leave(i): g.rows[i]=None;g.HB[:,i]=16;g.HK[:,:,i]=16
def fresh(i,y,x,lg,c,gi,key):
    """a prompt just read, coded at the start widths (hy372.run)"""
    P=y.P;enter(i,y,P,0,gi,key);g.lg[i]=lg[0];p=torch.arange(max(0,P-RING),P,device=N.DEV);s=slice(y.o,y.o+P)
    for m in g.M: j=m.layer_idx;g.S[g.sl[j],i]=H.g.S[j][0].float().transpose(-1,-2);g.c.st[j][i]=c.get_conv_state(j,state_idx=0)[0]
    for l,h,w in y.plan['state']: g.HB[l,i,h]=w
    k0={}
    for z,r,h,w in y.plan['kv']: k0.setdefault((z,r),[]).append((h,w))
    for z,m in enumerate(g.A):
        for r,v in enumerate((c.layers[m.layer_idx].keys,c.layers[m.layer_idx].values)):
            v=v[0].float();g.X[r,z,i,:,s]=v;w=y.rot[z].f(v,r);g.E[r,z,i][:,(p+y.o)%RING]=w[:,p];e=P//SEG*SEG if r==0 else max(0,P-SEG)
            for h,b in k0.get((z,r),()):
                if e and b<16: q=N.low(w[h,:e],r,16,b);w[h,:e]=q;g.X[r,z,i,h,y.o:y.o+e]=y.rot[z].b(q,r)
                g.HK[r,z,i,h]=b
            g.R[r,z,i,:,s]=w.to(g.R.dtype)
def save(y):
    """the exact store of row y before its token y.t, on the host"""
    i,n=y.i,y.P+y.t;s=slice(y.o,g.n);w=min(RING,n);j=torch.arange(g.n-w,g.n,device=N.DEV);h=lambda v:v.to('cpu',copy=True);assert (g.HK[:,:,i]<16).all()
    return dict(n=n,t=y.t,w=w,R=h(g.R[:,:,i,:,s]),X=h(g.X[:,:,i,:,g.n-w:g.n]),E=h(g.E[:,:,i][:,:,:,j%RING]),S=h(g.S[:,i].transpose(-1,-2)),conv={k:h(v[i]) for k,v in g.c.st.items()},lg=h(g.lg[i]),GEN=h(g.GEN[i,:y.t]),LP=h(g.LP[i,:y.t]),HB=g.HB[:,i].copy(),HK=g.HK[:,:,i].copy())
def load(I,Y,q,gi,key):
    """the store q into the rows I (texts Y), bit for bit the same in each"""
    d=N.DEV;n,w=q['n'],q['w'];j=torch.arange(g.n-w,g.n,device=d)%RING;R=q['R'].to(d);X=q['X'].to(d);E=q['E'].to(d);S=q['S'].to(d).transpose(-1,-2);lg,G,P=(q[k].to(d) for k in('lg','GEN','LP'));cv={k:v.to(d) for k,v in q['conv'].items()}
    for i,y in zip(I,Y):
        enter(i,y,n,q['t'],gi,key);g.R[:,:,i,:,y.o:g.n]=R;g.X[:,:,i,:,g.n-w:g.n]=X;g.S[:,i]=S;g.lg[i]=lg;g.GEN[i,:len(G)]=G;g.LP[i,:len(P)]=P;g.HB[:,i]=q['HB'];g.HK[:,:,i]=q['HK']
        for r in(0,1):
            for z in range(R.shape[1]): g.E[r,z,i][:,j]=E[r,z]
        for k,v in cv.items(): g.c.st[k][i]=v
    for r in(0,1):
        for z in range(R.shape[1]):
            if n>w:
                v=Y[0].rot[z].b(R[r,z][:,:n-w].float(),r)
                for i,y in zip(I,Y): g.X[r,z,i,:,y.o:g.n-w]=v
def shift(least):
    """all rows to the left by a multiple of 256 (the ring then stays as it is); least = columns the next text needs"""
    d=min([y.o for y in g.rows if y]+[g.n-least]);d=max(0,d)//RING*RING
    if d:
        for B in(g.X,g.R):
            for r in(0,1):
                for z in range(B.shape[1]): B[r,z,:,:,:g.n-d]=B[r,z,:,:,d:g.n].clone()
        g.MH[:,:,:g.n-d]=g.MH[:,:,d:g.n].clone();g.MH[:,:,g.n-d:]=-torch.inf;g.n-=d;g.col.fill_(g.n)
        for y in g.rows:
            if y: y.o-=d
# ---------------------------------------------------------------- one token
def step():
    """hy372.step without its KL: the token in g.tok goes in, the logits of the next come out"""
    g.MH.index_fill_(2,g.col,0.);g.lg.copy_(g.model(input_ids=g.tok,position_ids=g.pos,attention_mask=dict(full_attention=None,linear_attention=None),cache=g.c,use_cache=True,logits_to_keep=1).logits[:,-1].float());N.after();g.col.add_(1);g.pos.add_(1)
def sample(samp,stop):
    t=g.tr.clamp_max(g.T-1);k=draw(g.lg,g.U.gather(1,t)[:,0],samp)[:,None];f=g.FG.gather(1,t);x=torch.where(f>=0,f,k);g.DR.scatter_(1,t,k);g.GEN.scatter_(1,t,x);g.LP.scatter_(1,t,g.lg.log_softmax(-1).gather(1,x));g.tok.copy_(x);g.end.copy_(torch.where((g.end<0)&torch.isin(x[:,0],stop),g.tr[:,0],g.end));g.tr.add_(1)
def fold(at=None):
    """hy372.fold, every rounding stochastic with the coupled numbers: block of the row's group, place [layer, head]"""
    if g.dirty:
        L,b,h=g.HB.shape;g.pl=N.plan();g.dirty=False
        for q in g.pl: p=q['i'].cpu().numpy();q['u']=torch.from_numpy(g.grp[p//h%b]*(L*h)+p//(b*h)*h+p%h).to(N.DEV)
    n,V=g.S.shape[-2:];F=g.S.transpose(-1,-2).view(-1,V,n);D=g.UU.view(-1,V,n);tr=lambda v:v.transpose(-1,-2)
    for gi in {int(g.grp[y.i]):0 for y in g.rows if y}: y=next(y for y in g.rows if y and g.grp[y.i]==gi);g.UU[gi].uniform_(generator=g.gen.manual_seed(zlib.crc32(f'{g.key[gi]}|{y.t//P9 if at is None else at}'.encode())))
    for q in g.pl: F.index_copy_(0,q['i'],tr(scode(tr(F.index_select(0,q['i'])),q['w'],tr(D.index_select(0,q['u'])))))
def cuts():
    s=k=False
    for y in g.rows:
        for _,q,*u in (y.ev.get(y.t,()) if y else ()):
            if q=='s': g.HB[u[0],y.i,u[1]]=u[2];s=True
            else: N.setkv(u[0],u[1],y,0,u[2],u[3]);k=True
    if s or k: N.push(s,k)
def loop(samp,stop,look,ph,cap=None):
    """look() once in 9 tokens, before the token at whose end the matrices are coded: takes finished rows out, lets new ones in, False = nothing left. ph = place modulo 9 of the first token; cap = list that gets the logits"""
    stop=torch.tensor(stop,device=N.DEV,dtype=torch.long);g.mode='step';gr=key=None;st=0;graph=g.md=='graph' and N.DEV=='cuda';pool=torch.cuda.graph_pool_handle() if graph else None;g.rec=g.played=0;t0=time.time();g.busy=0
    while True:
        if (ph+st)%P9==PH and not look(): break
        cuts()
        if cap is not None: cap.append(g.lg.clone())
        sample(samp,stop);g.busy+=sum(y is not None for y in g.rows);assert g.n<g.C;g.h=min(g.C,(g.n//g.bk+1)*g.bk) if g.md=='graph' else g.n+1
        if graph and st>1 and g.n>=SEG:
            if key!=g.h:
                old,gr,key=gr,None,g.h
                try:
                    q=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(q,pool=pool): step()
                    gr=q;g.rec+=1
                except Exception as e: print('[hy375] NO GRAPH, going on as fast:',repr(e)[:400],flush=True);graph=False;torch.cuda.set_stream(torch.cuda.default_stream())
                old=None
            if graph: gr.replay();g.played+=1
            else: step()
        else: step()
        if (ph+st)%P9==PH: fold()
        for y in g.rows:
            if y and (d:=y.P+y.t+1)%SEG==0:
                for z in range(len(g.A)): N.put(z,0,y,y.o+d-SEG,y.o+d)
        g.n+=1;st+=1
        for y in g.rows:
            if y: y.t+=1
    g.mode=None;g.sec=(time.time()-t0)/max(1,st);g.st=st;del gr
    print(f'{g.b} rows, {st} steps, {g.sec:.4f} s a step, rows in work {g.busy/max(1,st*g.b):.2f} of all, graphs made {g.rec}, steps played {g.played}, peak GB {torch.cuda.max_memory_allocated()/2**30 if N.DEV=="cuda" else 0:.1f}',flush=True)
def ended(y,e):
    """(tokens, reason) if row y is over before its token y.t; e = place of its stop token or -1"""
    if 0<=e<y.lim: return e+1,'eos'
    if y.t>=y.lim: return y.lim,y.why
    return None
# ---------------------------------------------------------------- the two phases
def text(x,plan,u,lim,why,gen=None):
    y=Row();y.x,y.plan,y.u,y.lim,y.why,y.gen=x,plan,u,lim,why,gen;y.P=len(x['prompt_ids']);y.ev={};y.rot=ROT.get(x['group'])
    if y.rot is None: y.rot=ROT[x['group']]=[Rot(x['group'],z,dims()[-1],N.DEV) for z in range(len(g.A))]
    for e in plan['ev']: y.ev.setdefault(e[0],[]).append(e)
    return y
ROT={}
def trunks(Y,J,done,cap=None):
    """texts Y from their prompts to y.lim; done(y, n, reason) before its row is given up"""
    Pm=max(y.P for y in Y)
    for i,y in enumerate(Y):
        lg,c,P=H.prompt(g.model,dict(y.x,rid=y.x['group']));assert P==y.P
        if i==0: alloc(len(Y),Pm+max(y.lim for y in Y)+2*P9,max(y.lim for y in Y)+2*P9,len(Y),lg.shape[-1],{m.layer_idx:c.get_conv_state(m.layer_idx,state_idx=0) for m in g.M});g.n=Pm;g.col.fill_(Pm)
        fresh(i,y,y.x,lg,c,i,f"{y.x['id']}|trunk");del c;H.g.S=None
    if N.DEV=='cuda': torch.cuda.empty_cache()
    N.push();fold(-1)
    def look():
        e=g.end.tolist();ch=False
        for y in list(g.rows):
            if y and (r:=ended(y,e[y.i])): done(y,*r);leave(y.i);ch=True
        if ch: N.push()
        return any(g.rows)
    loop(J['samp'],J['stop'],look,0,cap);drop()
def shared(x):
    """the plan all arms follow up to the fork"""
    p=list(x['plan'].values());f=x['fork'];srt=lambda v:sorted(map(tuple,v))
    for q in p[1:]: assert srt(q['state'])==srt(p[0]['state']) and srt(q['kv'])==srt(p[0]['kv']) and srt(e for e in q['ev'] if e[0]<f)==srt(e for e in p[0]['ev'] if e[0]<f),'the arms differ before the fork'
    assert f%P9==PH and all(q['reach']>f for q in p);return dict(p[0],ev=[e for e in p[0]['ev'] if e[0]<f])
def check(x,J,n):
    m=g.model;e=dict(state=[],kv=[],ev=[]);y=text(x,e,unif(x['seed'],n),n,'max');cap=[];got=[];trunks([y],dict(J,stop=[]),lambda y,k,w:got.extend(g.GEN[y.i,:n].tolist()),cap);Z=torch.cat(cap[:n]).cpu();d=N.DEV
    g.mode=H.g.mode=None;p=torch.tensor([x['prompt_ids']],device=d);t=torch.tensor([got],device=d);W=m(input_ids=torch.cat([p,t],1),use_cache=False,logits_to_keep=n+1).logits[0,:n].float().cpu();o=m(input_ids=p,use_cache=True,logits_to_keep=1);S=[o.logits[0,-1].float()];c=o.past_key_values
    for i in range(n-1): S.append(m(input_ids=t[:,i:i+1],past_key_values=c,use_cache=True,logits_to_keep=1).logits[0,-1].float())
    S=torch.stack(S).cpu();kl=lambda a,b:float((a.softmax(-1)*(a.log_softmax(-1)-b.log_softmax(-1))).sum(-1).mean());a,b,s=kl(W,Z),kl(W,S),kl(S,Z);ok=a<=2*b+1e-5
    print(f"CHECK {'PASS' if ok else 'FAIL'}: nothing compressed, {n} sampled tokens of {x['id']}: KL a token of our loop against the model's whole pass {a:.2e}, of the model's own token path {b:.2e} (bar 2 x + 1e-5); our loop against that path {s:.2e}; top token the same {float((W.argmax(-1)==Z.argmax(-1)).float().mean()):.4f}",flush=True);assert ok,'the loop is not the model';return a,b
@torch.no_grad()
def run(name,model=None):
    J=json.load(open(A_+f'E-0191/specs/{name}.json'));out=A_+f'E-0194/b/{name}.jsonl';AR=list(J['rows'][0]['plan']);t00=time.time();old=[json.loads(l) for l in open(out) if l.endswith('\n')] if os.path.exists(out) else []
    if model is None: N.load(J['model'],torch.bfloat16)
    if os.path.exists(out) and open(out,'rb').read()[-1:] not in(b'',b'\n'): open(out,'ab').write(b'\n')
    F=open(out,'a');wr=lambda **k:(F.write(json.dumps(k)+'\n'),F.flush());have={(q['id'],q['couple'],q['arm']):q for q in old if 'arm' in q};full={(q['id'],q['couple']) for q in old if q.get('kind')=='couple'}
    if J.get('check'): check(J['rows'][0],J,J['check'])
    # ---- phase 1
    todo=[];st={};info={}
    for x in J['rows']:
        q=have.get((x['id'],-1,'trunk'))
        if q and q['reason']!='fork' or all((x['id'],c) in full for c in range(J['K'])): continue
        gen=x.get('gen');k=gen[:x['fork']] if gen else q['tokens'] if q else None
        if gen: assert len(gen)>x['fork'],'a given text must reach its fork'
        todo.append(text(x,shared(x),unif(x['seed'],x['fork']),x['fork'],'fork',k))
    todo.sort(key=lambda y:(y.lim,y.P))
    def done(y,n,why):
        x=y.x
        if (x['id'],-1,'trunk') not in have: wr(id=x['id'],couple=-1,arm='trunk',fork=x['fork'],n=n,reason=why,ended=why=='eos',tokens=g.GEN[y.i,:n].tolist())
        if why=='fork': st[x['id']]=save(y)
    while todo:
        C=max(y.P for y in todo)+max(y.lim for y in todo)+2*P9;b=int(os.environ.get('HY_ROWS','0')) or min(48,fit(C,1));B,todo=todo[:b],todo[b:];print(f'[hy375] {time.time()-t00:.0f} s: {len(B)} trunks, {len(todo)} wait',flush=True);trunks(B,J,done)
    print(f'[hy375] {time.time()-t00:.0f} s: trunks done, {len(st)} reach their fork, their stores hold {sum(v.numel()*v.element_size() for q in st.values() for v in [*q.values(),*q["conv"].values()] if torch.is_tensor(v))/2**30:.1f} GB on the host',flush=True)
    # ---- phase 2
    dup=J.get('dup',J['K']);wait=[(x,c,AR+([AR[0]+"'"] if c<dup else [])) for c in range(J['K']) for x in J['rows'] if x['id'] in st and (x['id'],c) not in full]
    if wait:
        least=max(st[x['id']]['n'] for x,_,_ in wait);end=lambda x:max(min(x['max'],p['reach']) for p in x['plan'].values());C=max(least,max(len(x['prompt_ids'])+end(x) for x,_,_ in wait))+RING+4*P9;sm=min(len(a) for *_,a in wait);na=max(len(a) for *_,a in wait);b=int(os.environ.get('HY_ROWS','0')) or fit(C,sm);b=min(max(b,na)//na*na,sum(len(a) for *_,a in wait))
        q=st[wait[0][0]['id']];alloc(b,C,max(end(x) for x,_,_ in wait)+2*P9,2*(b//sm)+2,len(q['lg']),{k:v[None] for k,v in q['conv'].items()});g.n=least;g.col.fill_(least);G={};tot=len(wait);last=[time.time()];print(f'[hy375] {b} rows of {C} columns, {tot} couples',flush=True)
        def look():
            e=g.end.tolist();ch=False
            for y in list(g.rows):
                if not y or not (r:=ended(y,e[y.i])): continue
                n,why=r;f=y.x['fork'];tk=g.GEN[y.i,:n].tolist();k=(y.x['id'],y.c);G[k]['tok'][y.a]=tk;leave(y.i);ch=True
                if (*k,y.a) not in have: wr(id=k[0],couple=y.c,arm=y.a,fork=f,reach=y.plan['reach'],max=y.x['max'],n=n,reason=why,ended=why=='eos',tokens=tk,lp=[round(v,6) for v in g.LP[y.i,f:n].tolist()],**(dict(dr=g.DR[y.i,f:n].tolist()) if y.gen is not None else {}))
                if len(G[k]['tok'])==len(G[k]['arms']):
                    T=G.pop(k)['tok'];z=T[AR[0]];un=lambda v:next((i for i,(p,q_) in enumerate(zip(v,z)) if p!=q_),None if len(v)==len(z) else min(len(v),len(z)));wr(id=k[0],couple=y.c,kind='couple',fork=f,first={a:un(v) for a,v in T.items() if a!=AR[0]})
            free=[i for i,y in enumerate(g.rows) if y is None]
            if ch or wait or g.n+2*P9>=g.C: shift(max([st[x['id']]['n'] for x,_,_ in wait],default=0))
            while wait and len(free)>=len(wait[0][2]) and len(G)<len(g.UU):      # r4982 died here: rows of several unfinished couples end apart, so three rows can be free while every noise set is taken
               
                x,c,A=wait.pop(0);I,free=free[:len(A)],free[len(A):];gi=min(set(range(len(g.UU)))-{v['gi'] for v in G.values()});q=st[x['id']];Y=[];u=torch.cat([unif(x['seed'],x['fork']),unif(x['seed']+7919*(c+1),end(x)-x['fork'])])
                for a in A:
                    p=x['plan'][a.rstrip("'")];l=min(x['max'],p['reach'],len(x['gen']) if x.get('gen') else 10**9);y=text(x,dict(p,ev=[v for v in p['ev'] if v[0]>=x['fork']]),u,l,'max' if l==x['max'] else 'full' if l==p['reach'] else 'given',x.get('gen'));y.c,y.a=c,a;Y.append(y)
                G[x['id'],c]=dict(gi=gi,arms=A,tok={});load(I,Y,q,gi,f"{x['id']}|{c}");ch=True
                if not any(v[0]['id']==x['id'] for v in wait): del st[x['id']]
            if ch: N.push()
            if time.time()-last[0]>60: last[0]=time.time();print(f'[hy375] {time.time()-t00:.0f} s: couples waiting {len(wait)} of {tot}, rows in work {sum(y is not None for y in g.rows)} of {g.b}, column {g.n}',flush=True)
            return any(g.rows)
        loop(J['samp'],J['stop'],look,PH);drop()
    F.close();print('[hy375] DONE',flush=True)
if __name__=='__main__': dict(run=run)[sys.argv[1]](*sys.argv[2:])
