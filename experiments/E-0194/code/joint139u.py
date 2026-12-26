"""joint139u.py: WRITTEN BY build139u.py, do not edit. = joint134.py (mode 'gen', KV 3 bit, oldest block to 2 bit in the 3-bit layout) with the rules LzO and
  LzU  as LzK, but the state's first stage is 8 bit in every head + FP8 queue + compensation from the first prompt token (two139u.py), charged spec 'ub' bytes, not the exact FP16 state. KV: 3 bit, oldest block to 2 bit when a new one does not fit; when all blocks are at 2 bit and nothing fits, the stored 8-bit state is converted once to plan2 and the freed bytes take new blocks at 3 bit
Spec: plan U8, cmp U8u, ub; plan2, cmp2, pb = the end plan. usage: joint139u.py --spec S --out O | joint139u.py cpu139u (needs specs/s139u.json)"""
import os,sys,json,types,numpy as np
CPUT=sys.argv[1:]==['cpu139u']
if CPUT: sys.argv=sys.argv[:1]+['--spec','/SSD/actquant_rloop/E-0191/specs/s139u.json'];os.environ['E93_MF']='6'
D0=os.path.dirname(os.path.abspath(__file__));sys.path[:]=[p for p in sys.path if os.path.abspath(p or '.')!=D0]
import torch
import score98 as S8     # the engine's; E-0194/code has a scorer of the same name, so it is loaded before this folder is on the path
assert hasattr(S8,'stage_of'),S8.__file__
sys.path.append(D0)
import replay104 as R,two139u as V2
import engine98f as EF,engine93hq as Q,packed98 as P,chunk169
C,BN,BR,T,d170=R.C,R.BN,R.BR,R.T,R.d170
_S=json.load(open(sys.argv[sys.argv.index('--spec')+1]));XB,WIN,B3,B2=_S['ub'],8388608,851968,589824;HB=lambda b:b*2048+256+(1024 if b==2 else 256);PB=_S['pb']
size=lambda x,b:(XB if x else PB)+WIN+sum(B3 if w==3 else B2 for w in b)
tgt=lambda n:(n-128)//128 if n>128 else 0
budget=lambda last:PB+WIN+B2*tgt(last)
PLAN=('St','LzO')      # state under the plan from the first prompt token
class Row:
    """ledger of one row: x = exact state, b = width of every packed block, a = number of leading 2-bit blocks"""
    def __init__(s,j,nb,M): s.j,s.M,s.x=j,M,j not in PLAN;s.b=[2 if j=='St' else 3]*nb;s.a=nb if j=='St' else 0;s.w=int(j[1:-1]) if j[0]=='W' else None;s.sx=None;s.first=None;s.mx=s.now()
    def now(s): return size(s.x,s.b)
    def add(s,k,n):
        """k new blocks after n cached tokens -> (old blocks to narrow (from, to), new blocks to write at 2 bit, convert the state?)"""
        n0,a0,x0=len(s.b),s.a,s.x;s.b+=[2 if s.j=='St' else 3]*k;s.a+=k*(s.j=='St')
        while s.j[:2]=='Lz' and s.now()>s.M:
            if s.x and (s.j=='LzS' or s.a==len(s.b)): s.x=False;s.sx=n
            else: assert s.a<len(s.b),('does not fit',s.j,n,s.now(),s.M);s.b[s.a]=2;s.a+=1
            s.first=s.first or n
        return (a0,min(s.a,n0)) if s.a>a0 and a0<n0 else None,list(range(max(a0,n0),s.a)) if s.j!='St' else [],x0 and not s.x
# ---------------------------------------------------------------- 2-bit groups in the 3-bit layout. Groups of 128 on the last axis
bf=lambda x:x.to(torch.bfloat16)
def level(mn,mx2): mn,mx2=bf(mn).float(),bf(mx2).float();return bf(mn+7*((mx2-mn)/3)),bf(mn)     # what a 2-bit store keeps (min, max in BF16) -> (max', min) of the 3-bit layout
def conv2(c,mx,mn):
    """3-bit codes [..., 128], max, min [...] -> 2-bit codes, max', min: brk193s 'gain' (the codes of rounding the stored value again, offset and step refitted to the stored values); also squared error and energy about the mean, in 3-bit steps"""
    r=c.float();mx,mn=mx.float(),mn.float();d=((mx-mn)/7).clamp_min(1e-10);k=(r*3/7).round();g=k*7/3;m=r.mean(-1);u=g.mean(-1);q=r-m[...,None];e=(q*q).sum(-1);sl=((q*g).sum(-1)/e.clamp_min(1e-9)).clamp_min(.5);A=m-u/sl;B=7/(3*sl);ok=mx>mn
    X,N=level(torch.where(ok,mn+d*A,mn),torch.where(ok,mn+d*(A+3*B),mn));return k.int(),X,N,((A[...,None]+k*B[...,None]-r)**2).sum()*1.,e.sum()
def view(Ly,r,role,a,b):
    """codes, max, min of blocks [a, b) as views of the 3-bit arena; groups on the last axis once unpacked"""
    c,mx,mn=Ly.view(r,role,3,Ly.Tcap);return (c[:,:,a*12:b*12],mx[:,:,a:b],mn[:,:,a:b]) if role=='K' else (c[:,a*128:b*128],mx[:,a*128:b*128],mn[:,a*128:b*128])
def codes(c,mx): return Q.unpack3_codes(c).reshape(*mx.shape,128)
def store(v,k,X,N): v[0].copy_(Q.pack3(k.reshape(*k.shape[:-2],-1)));v[1].copy_(X);v[2].copy_(N)
def lower(Ly,r,a,b,acc=None):
    for i,role in enumerate('KV'):
        v=view(Ly,r,role,a,b);*z,e,n=conv2(codes(v[0],v[1]),v[1],v[2]);store(v,*z)
        if acc is not None: acc[i,0]+=e;acc[i,1]+=n
def put2(Ly,r,b):
    """block b from the exact window at 2 bit (the window still holds it)"""
    p=torch.arange(b*128,b*128+128,device=Ly.wk.device)%Ly.wk.shape[2]
    for role,w in(('K',Ly.wk),('V',Ly.wv)):
        x=w[r][:,p].float();x=(x.transpose(1,2) if role=='K' else x);x=x.reshape(*x.shape[:2],-1,128);mn,mx=x.amin(-1),x.amax(-1);k=((x-mn[...,None])/((mx-mn)/3).clamp_min(1e-10)[...,None]).round().clamp(0,3).int();store(view(Ly,r,role,b,b+1),k,*level(mn,mx))
def stored(s,sl,r,nb):
    """widths read from the stored codes (2 if every code of the block is <= 3): [layer, K / V, block]"""
    o=[]
    for i in s.att:
        for role in 'KV': v=view(sl.cache.layers[i],r,role,0,nb);k=codes(v[0],v[1]);o.append(3-(k.amax((0,1,3)) if role=='K' else k.reshape(k.shape[0],nb,-1).amax((0,2))).le(3).int())
    return torch.stack(o).reshape(len(s.att),2,nb).cpu().numpy()
half=lambda j:False      # no exact state in this driver
CHK=os.environ.get('J107_CHK')=='1'
class J: K=4;hmax=0.;led={};rows=[];ref=None;kn=None;ke=None;by=None;n2=None;met={};bad=[];chk=0;last={};rep=False;ev={}
def install(rows,rep):
    assert not rep;V2.install0(rows);ap0,b0,P0=BR.apply185,BN.EI.build,EF.EngineF._pack_rows;N=len(rows);j=[x['meta']['j'] for x in rows];plen=[len(x['prompt_ids']) for x in rows];J.rows=rows;J.rep=rep;assert all(a in('LzO','LzU') for a in j);J.K=K=next((i for i in range(1,N) if j[i]=='E'),N) if rep else 1
    if rep: assert N%K==0 and j[:4]==['E','St','LzS','LzK'] and j==j[:K]*(N//K) and all(rows[i][q]==rows[i-i%K][q] for i in range(N) for q in('prompt_ids','hist','n_end'))
    M=[x['meta'].get('M') or budget(x['meta']['last']) for x in rows];T.ex=[False]*N;w0k=[2 if a=='St' else 3 for a in j]      # KV width of the prompt
    def apply(eng,sl,todo,rid2row,hook):
        for r,a in todo:
            assert a==(['exact'] if T.ex[r] else ['rsr']) and len(sl.items[r]['_gen'])==1,(r,a)
            if a==['exact']: R.exact(sl.state['S'],r,[r+1] if rep and j[r]=='E' else ())
        rs=[(r,a) for r,a in todo if a==['rsr']]
        if rs: ap0(eng,sl,rs,rid2row,hook)
    def rnd(S,r):
        for d in S.values(): d['f32'][r]=d['f32'][r].half().float()
    def pack(s,sl):
        late=[]
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);t,d0=s._target(n),sl.done.get(r,0)
            if t>d0:
                assert (t-d0)%128==0 and d0==128*len(L.b),(r,n,t,d0,len(L.b));old,new,cx=L.add((t-d0)//128,n)
                if old:
                    for i in s.att: lower(sl.cache.layers[i],r,*old,J.ke[r])
                if new or cx: late.append((r,n,new,cx))
                if old or new or cx: J.ev[r]=J.ev.get(r,0)+1
            if L.w==n: L.x=False;L.sx=L.first=n;late.append((r,n,[],True))
        P0(s,sl)
        for r,n,new,cx in late:
            for b in new:
                for i in s.att: put2(sl.cache.layers[i],r,b)
            if cx: T.err[r]=V2.convert(s,sl,r,ap0);print(f'[j107] row {r} {rows[r]["rid"]}: state converted at {n} tokens, {sum(w==2 for w in J.led[r].b)} of {len(J.led[r].b)} KV blocks at 2 bit, ledger {J.led[r].now()}',flush=True)
        for r,L in J.led.items():
            if sl.items[r] is None: continue
            n=int(sl.lens[r]);b=L.now();L.mx=max(L.mx,b);J.by[r,n]=b;J.n2[r,n]=L.a;J.last[r]=n
            if j[r][:2]=='Lz' and b>M[r]: J.bad.append(('over M',r,n,b,M[r]))
        for r in range(N):      # what is stored against the ledger
            L=J.led[r]
            if sl.items[r] is None or j[r][:2]!='Lz' or not L.first: continue
            n=int(sl.lens[r])
            if rep and j[r]=='LzK' and r not in J.met and not J.led[r-1].x and not L.x and J.led[r-1].b==L.b: J.met[r]=n
            m=J.met.get(r) if rep else None
            if (m and n>=m and (n==m or sl.done[r]>J.chk_d.get(r,0))) or (not rep and sl.done[r]>J.chk_d.get(r,0) and (CHK or len(L.b)%16==0)):
                J.chk_d[r]=sl.done[r];w=stored(s,sl,r,len(L.b));J.chk+=1;ok=(w==np.array(L.b)).all() and V2.okmode(sl,r,L.x)
                if m: v=stored(s,sl,r-1,len(L.b));ok=ok and (v==w).all() and all(int(d['mode'][r-1])==2 for d in sl.state['S'].values())
                if not ok: J.bad.append(('stored widths',r,n))
    def build(*a,**k):
        eng,ctx=b0(*a,**k);T.eng=eng;dev=eng.dev;A=len(eng.att);assert V2.nbytes(eng.state_store.lay)==XB and V2.nbytes(V2.W.L)==PB,('plan bytes',V2.nbytes(eng.state_store.lay),V2.nbytes(V2.W.L))
        assert A==8 and all(2*A*eng.nkv*P.part_bytes(w,128,eng.hd)==z for w,z in((3,B3),(2,B2))) and 2*A*eng.nkv*EF.W*eng.hd*2==WIN and all(eng._target(n)==128*tgt(n) for n in(100,128,129,255,256,257,1000)),'KV bytes'
        end=max(p+x['n_end'] for p,x in zip(plen,rows))+1;J.by=np.zeros((N,end),np.int64);J.n2=np.zeros((N,end),np.int16);J.ke=torch.zeros(N,2,2,device=dev);J.chk_d={};J.nst=0;c=[0];pf,st,sp0,at0=eng.prefill,eng.step,eng.specs_of,eng.attend
        if rep: T.ref=torch.arange(0,N,device=dev)//K*K;T.num=torch.zeros(24,N,4,device=dev);J.kn=torch.zeros(A,N,2,device=dev);T.kl=torch.full((N,end),float('nan'),device=dev);T.rd=torch.full((N,end,24,2),float('nan'),dtype=torch.float16,device=dev);J.ka=torch.full((N,end,A),float('nan'),dtype=torch.float16,device=dev)
        def prefill(ids,*b,**q):
            r=c[0];c[0]+=1;assert list(ids)==rows[r]['prompt_ids'];BR.B.FP['on']=T.ex[r];w0=chunk169.CK['w'];assert w0==3;chunk169.CK['w']=w0k[r];J.cur=r
            try: out=pf(ids,*b,**q)
            finally: BR.B.FP['on']=False;chunk169.CK['w']=w0
            e=-(-len(ids)//128);want=1 if T.ex[r] else e;assert len(d170.TC)==24 and set(d170.TC.values())=={want},('encodes of the prompt',d170.TC,want);d170.TC.update({q:e for q in d170.TC});return out
        def specs(L):      # read by join, right after the row's prefill
            assert L==plen[J.cur];return sp0(L) if w0k[J.cur]==3 else S8.specs_static(eng.att,[2]*A,[2]*A)
        def attend(module,*b,**q):
            o=at0(module,*b,**q);x=o.reshape(N,-1).float();y=x[T.ref];J.kn[eng.att.index(module.layer_idx)].copy_(torch.stack([(x-y).square().sum(-1),y.square().sum(-1)],-1));return o
        def step(sl,toks,m=None):
            if not J.led:
                for r in range(N):
                    J.led[r]=Row(j[r],sl.done[r]//128,M[r]);assert sl.done[r]==128*tgt(plen[r]) and all(sl.rows[r][i][0][0][:2]==(w0k[r],)*2 for i in eng.att)
                    if j[r][:2]=='Lz' and J.led[r].now()>M[r]: J.bad.append(('the prompt does not fit precisely',r))
            hf=[r for r in range(N) if half(j[r]) and J.led[r].x and sl.items[r] is not None]
            if hf and not rep and 'E' not in j:
                for d in sl.state['S'].values():
                    x=d['f32'];y=x.half();x.copy_(y)
                    if J.nst%512==0: J.hmax=torch.maximum(torch.as_tensor(J.hmax,device=dev),y[torch.tensor(hf,device=dev)].abs().max().float())
            elif hf:      # what the step reads is an FP16 value
                i=torch.tensor(hf,device=dev)
                for d in sl.state['S'].values():
                    h=d['f32'][i].half();d['f32'][i]=h.float()
                    if J.nst%256==0: J.hmax=torch.maximum(torch.as_tensor(J.hmax,device=dev),h.abs().max().float())
            J.nst+=1
            if not rep: return st(sl,toks,m)
            live=[r for r in range(N) if sl.items[r] is not None];p=[int(sl.lens[r]) for r in live];lg=st(sl,toks,m);i,q=torch.tensor(live,device=dev),torch.tensor(p,device=dev);l=torch.log_softmax(lg.reshape(N,-1).float(),-1)
            kl=torch.cat([(y.exp()*(y-l[b:b+16].double())).sum(-1).float() for b in range(0,N,16) for y in(l[T.ref[b:b+16]].double(),)])
            T.kl[i,q]=kl[i];z=T.num;T.rd[i,q]=torch.stack([z[...,0]/z[...,1],z[...,2]/z[...,3]],-1).transpose(0,1)[i].half();J.ka[i,q]=(J.kn[...,0]/J.kn[...,1]).T[i].half();return lg
        eng.prefill,eng.step,eng.specs_of=prefill,step,specs
        if rep: eng.attend=attend
        return eng,ctx
    BR.apply185,BN.EI.build,EF.EngineF._pack_rows=apply,build,pack
def finish(out):
    C.finish(out);rows=J.rows;N=len(rows);bad=J.bad;j=[x['meta']['j'] for x in rows];p=[len(x['prompt_ids']) for x in rows];g=T.eng.graph_info;L=[J.led[r] for r in range(N)];sx=np.array([p[r] if j[r] in PLAN else L[r].sx or -1 for r in range(N)]);first=np.array([l.first or -1 for l in L]);la=np.array([J.last.get(r,p[r]) for r in range(N)]);M=np.array([l.M for l in L]);mx=np.array([l.mx for l in L]);bad+=V2.finish(out,np.array(p),la,np.array([-1 if L[r].sx is None else L[r].sx for r in range(N)]));ke=J.ke.cpu().numpy()
    if '--no-graph' not in sys.argv and not(g['failed'] is None and g['replays']>0): bad.append(('graph',g))
    for r in range(N):
        if j[r] in('LzU','LzO') and mx[r]>M[r]: bad.append(('over M',rows[r]['rid'],mx[r],M[r]))
    for a in dict.fromkeys(j):
        i=[r for r in range(N) if j[r]==a];f=lambda x:(lambda x:f'{int(np.median(x))} [{x.min()}, {x.max()}]' if len(x) else 'never')(np.array([v for v in x if v>=0]))
        print(f'[j107] {a}: rows {len(i)}, largest ledger {mx[i].max()} B (budget {M[i].min()} to {M[i].max()}; largest share {(mx[i]/M[i]).max():.4f}), first release {f(first[i])}, state under the plan from {f(sx[i])}, 2-bit blocks at the end {f([L[r].a for r in i])} of {f([len(L[r].b) for r in i])}'+(f', KV 3 -> 2 relative squared error K {ke[i,0,0].sum()/ke[i,0,1].sum():.4f} V {ke[i,1,0].sum()/ke[i,1,1].sum():.4f}' if ke[i].sum()>0 else ''),flush=True)
    d=dict(j=j,rids=[x['rid'] for x in rows],plen=p,M=M,maxb=mx,first=first,state=sx,last=la,ledger=J.by,n2=J.n2,ke=ke,err_rows=sorted(T.err),err=np.stack([T.err[r] for r in sorted(T.err)]) if T.err else np.zeros(0))
    if J.rep:
        f=lambda y:y.cpu().numpy().reshape(N//J.K,J.K,*y.shape[1:]);kl,rd=f(T.kl),f(T.rd);met=np.array([J.met.get(r,-1) for r in range(3,N,J.K)]);d.update(kl=kl,tot=rd[...,0],loc=rd[...,1],ka=f(J.ka),met=met,texts=[x['group'] for x in rows[::J.K]]);print('[j107] met at',met.tolist(),'; mean KL',dict(zip(j[:J.K],np.nanmean(kl,(0,2)).round(5).tolist())),'graph',g,flush=True)
        if np.nanmax(np.abs(kl[:,0]))!=0: bad.append('KL of E')
        if (met<0).any(): bad.append(('never met',met.tolist()))
        for t in range(N//J.K):
            f0=first[J.K*t+2];x=kl[t,2:,p[J.K*t]:min([f0]+[int(a[1:-1]) for a in j[4:J.K]])]
            if first[J.K*t+3]!=f0 or np.abs(kl[t,2,:f0]-kl[t,3,:f0])[p[J.K*t]:].max()>0 or np.abs(x-x[:1]).max()>0: bad.append(('the FP16 rows differ before their first release',t))
        q=np.concatenate([kl[t,2,p[J.K*t]:first[J.K*t+2]] for t in range(N//J.K)]);print(f'[j107] FP16 state before the first release: mean KL to the FP32 state {q.mean():.2e}, largest {q.max():.2e} (St {np.nanmean(kl[:,1]):.2e})',flush=True)
        for t in range(N//J.K): i=J.K*t+3;print(f'[j107] {rows[i]["group"]}: prompt {p[i]}, budget {M[i]} B, first release {first[i]}, state LzS {sx[i-1]} LzK {sx[i]}, met at {met[t]}, tokens left after it {la[i]-met[t]}',flush=True)
    if not np.isfinite(float(J.hmax)): bad.append('FP16 overflow')
    np.savez_compressed(out+'.j107.npz',**d);print(f'[j107] largest |state| held in FP16 {float(J.hmax):.1f}; stored widths read back {J.chk} times; '+('ALL CHECKS PASS' if not bad else f'FAIL (output written), {len(bad)}: {bad[:6]}'),flush=True);assert not bad
def main():
    arg=lambda n:sys.argv[sys.argv.index(n)+1];S=json.load(open(arg('--spec')));rows=S['rows'];assert S['mode']=='gen' and (S['plan'],S['cmp'])==('U8','U8u') and C.NAME=='U8u' and (S['plan2'],S['cmp2']) in (('E32','P124_E32'),('DB7','P103_DB7'),('HX1017','HX1017_u2'),('HX1017','P103_HX1017')) and os.path.basename(os.environ['E194_PLANB'])==S['plan2']+'.pt' and os.environ['E194_CMPB']==S['cmp2'] and all(x['sched']==[[1,['rsr']]] and x['meta']['j'] in('LzU','LzO') for x in rows) and BN.EI.MF==len(rows),(C.NAME,BN.EI.MF)
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','0' if S['mode']=='replay' else '16']
    BN.install=lambda:install(rows,S['mode']=='replay');BN.main();finish(arg('--out'))
if __name__=='__main__':
    if CPUT: import cpu139u;cpu139u.old(sys.modules['__main__'])
    else: main()
