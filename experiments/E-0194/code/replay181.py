"""replay181.py = price164h.py's run (same texts, cuts, labels, reference KV, deployed state codec in closed loop, constants P75_const = U{w}u), but the write error of a state head is stored IN PARTS, so that the damage under ANY write constants can be computed later with no replay (score181.py). price103.py / price164h.py are read at run time and changed, never edited. KV heads are not priced here (p164h / p179h have them)
FOR a head, a width w, a write t: decoded state - exact write = law + noise, law = a M0 + b D + c E; M0 = matrix part before the write (old content, state without its queue of 8), D = what the exact write does to it (gate decay and erase, A - M0), E = the write that leaves the queue (new content)
  L_t = d N_k / d state after write t, through all later reads. N_k = sum of log p(label) over the OUTPUT PIECE k = tokens PB[k] .. PB[k+1] - 1 after the cut, labels drawn as in p164h (same numbers). Pieces are apart, so their labels are independent: damage up to a horizon = half the sum over the pieces of (effect)^2
  one backward pass a piece (its window ends with the piece), then ONE pass of the codec for all pieces and all layers together: L is made again in blocks of RG tokens from its value at the block's end, so the long window needs no adjoint store (p164h: 26 GB for 6 rows of 2,048)
OUT.npz, axes [text, cut s, 24, 32, ...], K pieces, widths 2 3 4 6 8:
  st_P  [5, K, 4]     sum_t <L_t, x> for x = M0, D, E, e; closed loop of that width. e = the WHOLE error, law included (matrix + FP8 queue), so noise after a law (a, b, c) = e - a M0 - b D - c E, and sum over pieces of e + st_C = p164h's st_S1 when the pieces end at 2,048
  st_H  [5, K+1, 10]  sum_t <L_t, x><L_t, y>, pairs in the order PAIRS: sums of squares and all cross products of one write; the last of K+1 = with L of all pieces that end by CUM (2,048), so its (e, e) is p164h's st_I[.., 1]
  st_C  [5, K]        the conversion at s (whole state coded once), apart from the law: a transition pays it, a static plan does not
  st_X  [5, 10]       sum_t <x, y> of the matrices themselves: the law fit of THIS replay (mkcmp.fit's normal equations)
  st_P0 [K, 3]        as st_P for M0, D, E on the EXACT trajectory (no width in it)
  st_F  [K, NA]       the same for old content with the loss carried through time: the state loses the share -ALF of its matrix part at EVERY write, S' = write(S) + alf M0(S): a lost part is not lost twice. st_F / alf -> st_P0[.., 0] for alf -> 0; a straight line in a overstates the loss as soon as |a| x writes is not small
  N [text, s, K]; rids, plen, s, parts, widths, alf, pairs, a_ref (law on file of these constants)
usage  replay181.py OUT.npz SPEC[,SPEC] SET LO HI [B] | tiny [OUT.npz] (CPU, container) | check OUT.npz P164H.npz (parity on the real model)
env    S 1152, PB 0,64,256,1024,2048,4096,6912 (a multiple of 128 at the end; all texts have 8,193 tokens, so s + end <= 8,192), RG 16 tokens a block, LG 24 layers at once, CONST npz of constants (default P75_const), SEED, KREF 4, KVC OURS"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
_pb=os.environ.get('PB') or '0,64,256,1024,2048,4096,6912';os.environ['PARTS']=_pb;os.environ['HOR']=_pb.split(',')[-1];os.environ.setdefault('S','1152')
_t=open(os.path.join(HERE,'price164h.py')).read();_e="g=globals();n_=g['__name__']";assert _t.count(_e)==1;_n=__name__;exec(compile(_t[:_t.index(_e)],'price164h(181)','exec'),globals())      # -> s = price103's text as p164h changes it, rep()
rep("Lw=torch.empty(T+1,*L.shape,device=L.device,dtype=L.dtype)","Lw=None");rep("Lw[t+1]=L;","");rep("Lw[0]=L;price_state(ctx.j,q,k,v,g,be,sv[0],do,Lw)","keep181(ctx.j,q,k,v,g,be,sv[0],do)")
rep("gp=torch.zeros(np_(),*kv.shape[:3],m,kv.shape[-1],device=kv.device,dtype=kv.dtype)","gp=None");rep(";gp[part(a),r,:,:,:P+t]+=gr[1+r][:,:,:P+t]","");rep("price_kv(ctx.li,gp,kv[:,:,:,:m]);","")
rep("w=torch.ones(R,HOR,device=G.dev)","w=torch.zeros(R,HOR,device=G.dev);w[:,C.piece[0]:C.piece[1]]=1")
rep("from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF\n    G.fw=fw;","from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as AF\n    globals()['AF']=AF;G.fw=fw;")
_i=s.rindex("if __name__=='__main__'");exec(compile(s[:_i],'price103(181)','exec'),globals())
RG,LG,CUM=int(E('RG') or 16),int(E('LG') or 24),2048;ALF=(-1e-4,-3e-4,-1e-3,-3e-3,-1e-2,-3e-2,-1e-1);PAIRS=[(i,j) for i in range(4) for j in range(i,4)];PI,PJ=map(list,zip(*PAIRS));JOB={}
def keep181(j,q,k,v,g,be,S,do):
    """one layer of one backward pass, to the host; the longest window's inputs serve all pieces (a shorter window is its beginning)"""
    if C.only and j not in C.only: return
    J=JOB.setdefault(j,dict(do={}));J['do'][C.ip]=do.detach().cpu()
    if len(q)>J.get('n',0): J.update(n=len(q),x=[z.detach().cpu() for z in(q,k,v,g,be)],S=S.detach().cpu())
def er(M,k,g,be): return g*(M-be*k[...,:,None]*(k[...,None,:]@M))      # g, be, k with the axes of M
@torch.no_grad()
def replay(R):
    """JOB -> dict name -> [R, 24, 32, ..] (float64)"""
    js=sorted(JOB);nk,nw,na=len(PB)-1,len(W),len(ALF);T=JOB[js[0]]['n'];end=[min(e,T) for e in PB[1:]];sh=dict(P=(nw,nk,4),H=(nw,nk+1,10),C=(nw,nk),X=(nw,10),P0=(nk,3),F=(nk,na));out={a:torch.zeros(R,24,32,*b,dtype=torch.float64) for a,b in sh.items()};dev=G.dev
    for l0 in range(0,len(js),LG):
        jj=js[l0:l0+LG];n=len(jj)*R*32;x2=Q.x2;up=lambda i,a,b:torch.cat([JOB[j]['x'][i][a:b] for j in jj],1).to(dev);dt=JOB[jj[0]]['S'].dtype
        dos=lambda p,a,b:torch.cat([JOB[j]['do'][p][a:b] for j in jj],1).to(dev)
        blk=[(a,min(T,a+RG)) for a in range(0,T,RG)];live=[[p for p in range(nk) if end[p]>a] for a,_ in blk];Lb={};L={}
        def back(L,ps,a,b,keep):
            """L [n, pieces, K, V] after write b - 1 -> before the read of token a; keep: also the values after every write"""
            q,k,g,be=(up(i,a,b) for i in(0,1,3,4));d=torch.stack([dos(p,a,b) for p in ps],2);o=[None]*(b-a)
            for t in range(b-a-1,-1,-1):
                if keep: o[t]=L
                L=L+q[t][:,None,:,None]*d[t][:,:,None];c=-(be[t]*g[t])[:,None,None,None]*(k[t][:,None,None]@L);L=g[t][:,None,None,None]*L+k[t][:,None,:,None]*c
            return L,o
        z0=lambda m:torch.zeros(n,m,K,V,device=dev,dtype=dt);cur=None;pv=[]
        for i in range(len(blk)-1,-1,-1):      # the pieces that are alive only grow towards the start; new ones start from zero
            ps=live[i];cur=z0(len(ps)) if cur is None else torch.cat([z0(len(ps)-len(pv)),cur],1);assert ps[len(ps)-len(pv):]==pv;Lb[i]=cur.cpu();cur,_=back(cur,ps,*blk[i],False);pv=ps
        hd=torch.arange(32,device=dev).repeat(R);cs=[Q.sel(C.const.rows(j,hd),W) for j in jj];c={a:torch.cat([y[a] for y in cs],1 if a in 'ha' else 0) for a in cs[0]};tt=C.tt.repeat_interleave(32).repeat(len(jj))
        S=torch.cat([JOB[j]['S'] for j in jj]).to(dev);M=narrow(S,c,tt-1);acc={a:torch.zeros(n,*b,device=dev,dtype=torch.float64) for a,b in sh.items()};fl=lambda y:y.reshape(*y.shape[:-2],-1)
        acc['C'][:,:,pv]+=(fl(cur).double()@fl((M-S).transpose(0,1)).transpose(1,2).double()).transpose(1,2)
        P=torch.zeros(n,8,K,device=dev,dtype=dt);U=torch.zeros(n,8,V,device=dev,dtype=dt);Pe,Ue=P,U;d=z0(na);al=torch.tensor(ALF,device=dev,dtype=dt)[:,None,None];ix=lambda w:[w,nw+w,3*nw,2*nw+w]
        for i,(a,b) in enumerate(blk):
            ps=live[i];_,Ls=back(Lb.pop(i).to(dev),ps,a,b,True);q,k,v,g,be=(up(z,a,b) for z in range(5));do=torch.stack([dos(p,a,b) for p in ps],2);cu=[y for y,p in enumerate(ps) if end[p]<=CUM]
            for t in range(b-a):
                qt,kt,vt,gt,bt=q[t],k[t],v[t],g[t],be[t];e4=lambda z:z[:,None,None,None]
                Ad=er(d,kt[:,None],e4(gt),e4(bt));acc['F'][:,ps]+=(do[t].double()@(qt[:,None,None]@Ad)[:,:,0].transpose(1,2).double())
                Mx=S-Pe.transpose(1,2)@Ue;Dx=er(Mx,kt,x2(gt),x2(bt))-Mx;He=x2(gt)*(Pe-x2(bt)*kt[:,None]*(Pe@kt[...,None]));Ex=He[:,0,:,None]*Ue[:,0,None];d=Ad+al*(Mx[:,None]+d);Pe,Ue=torch.cat([He[:,1:],(bt[:,None]*kt)[:,None]],1),torch.cat([Ue[:,1:],vt[:,None]],1)
                E_=(x2(gt)*(P[:,:1]-x2(bt)*kt[:,None]*(P[:,:1]@kt[...,None])))[:,0,:,None]*U[:,0,None];Dw=torch.stack([er(y,kt,x2(gt),x2(bt))-y for y in M]);M0=M
                M,P,U,e,_,qe=Q.write(M,P,U,kt,vt,gt,bt,tt+a+t,W,c);S=adv(S,kt,vt,gt,bt)
                Y=fl(torch.cat([M0,Dw,e+qe,torch.stack([E_,Mx,Dx,Ex])]).transpose(0,1).contiguous());Z=(fl(Ls[t])@Y.transpose(1,2)).double();Ls[t]=None;YY=(Y@Y.transpose(1,2)).double();m=3*nw
                zw=torch.stack([Z[:,:,ix(w)] for w in range(nw)],1);acc['P'][:,:,ps]+=zw;acc['H'][:,:,ps]+=zw[...,PI]*zw[...,PJ]
                if cu: y=zw[:,:,cu].sum(2);acc['H'][:,:,nk]+=y[...,PI]*y[...,PJ]
                acc['P0'][:,ps]+=Z[:,:,m+1:m+4]
                for w in range(nw): h=ix(w);acc['X'][:,w]+=YY[:,[h[y] for y in PI],[h[y] for y in PJ]]
        for a in out: out[a][:,jj]=acc[a].view(len(jj),R,32,*sh[a]).transpose(0,1).cpu()
    return out
def batch181(m,X,seed):
    global HOR,PB;full=HOR,PB;prefix(m,X);R=len(C.rows);o={};JOB.clear()
    if R:
        N=np.zeros((R,len(PB)-1))
        for ip,(a,b) in enumerate(zip(full[1],full[1][1:])): HOR=-(-b//128)*128;PB=(0,HOR);C.piece,C.ip,C.lab=(a,b),ip,None;N[:,ip]=window(m,True,seed)      # the window's own blocks end with it
        HOR,PB=full;C.st=C.kv=C.past=C.pS=None
        if G.dev=='cuda': torch.cuda.empty_cache()
        z=replay(R)
    for a in('P','H','C','X','P0','F','N'):
        y=np.asarray(N if a=='N' else z[a]);t=np.full((len(X),len(SS),*y.shape[1:]),np.nan,np.float64 if a=='N' else np.float32)
        for r,(i,s_) in enumerate(C.rows): t[i,SS.index(s_)]=y[r]
        o['N' if a=='N' else 'st_'+a]=t
    return o
def save(out,o,X,**kw):
    np.savez(out+'.tmp.npz',**{k:np.concatenate([q[k] for q in o]) for k in o[0]},rids=[q['rid'] for q in X],plen=[len(q['prompt_ids']) for q in X],s=SS,parts=PB,widths=W,alf=ALF,pairs=PAIRS,a_ref=C.const.z['a'].double().cpu().numpy(),h_ref=C.const.z['h'].double().cpu().numpy(),cum=CUM,kref=KREF,kvc=KVC,const=E('CONST') or 'P75_const',**kw);os.replace(out+'.tmp.npz',out)
def main181():
    a=sys.argv[1:]
    if a[0] in('tiny','check'): return globals()[a[0]+'181'](*a[1:])
    chk();out,sp,st,lo,hi=a[:5];B=int(a[5]) if len(a)>5 else 1;seed=int(E('SEED') or 0);A=rows(sp,st);X=A[int(lo):int(hi)];assert X and all(valid(x,s_) for x in X for s_ in SS),'a text is too short for this cut and window';print('texts',len(A),'taken',len(X),'cuts',SS,'pieces',PB,flush=True);m=install();C.const=Q.Const(E('CONST') or None);o=[]
    for i in range(0,len(X),B):
        t0=time.time();torch.cuda.reset_peak_memory_stats();o.append(batch181(m,X[i:i+B],seed));r=o[-1];assert all(np.isfinite(r[k]).all() for k in r),'not finite'
        print(i,len(X),f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB N',r['N'].round(1).tolist(),'| mean (e)^2 of a head by width, summed over pieces',(r['st_P'][...,3]**2).sum(-1).mean((0,1,2,3)).round(6).tolist(),flush=True);save(out,o,X[:i+B],seed=seed,spec=sp,label=LAB)
    print('ok')
def check181(f,ref):
    """parity on the real model: the parts put together again = the price on file for the same text, cut, labels and constants"""
    z,y=np.load(f),np.load(ref);r=[y['rids'].tolist().index(x) for x in z['rids']];k=[i for i,e in enumerate(z['parts'][1:]) if e<=2048];assert z['parts'][k[-1]+1]==2048==y['hor'] and int(z['kref'])==int(y['kref']) and str(z['kvc'])==str(y['kvc']);ok=True
    for a,s_ in enumerate(z['s'].tolist()):
        b=y['s'].tolist().index(s_);n=np.abs(z['N'][:,a,k].sum(-1)/y['N'][r,b]-1).max();print('cut',s_,'log p of the drawn labels, largest relative difference',f'{n:.1e}');ok&=n<1e-3
        S=(z['st_P'][:,a,...,k,3].sum(0)+z['st_C'][:,a][...,k].sum(-1)).reshape(-1,5);I=z['st_H'][:,a,...,-1,9].reshape(-1,5);S0,I0=y['st_S1'][r,b].reshape(-1,5),y['st_I'][r,b][...,1].reshape(-1,5)
        for n_,u,v in(('S1',S,S0),('I after the cut',I,I0)):
            for w in range(5): q=np.corrcoef(u[:,w],v[:,w])[0,1];t=(u[:,w]**2).sum()/(v[:,w]**2).sum();g=q>.99 and abs(t-1)<.05;ok&=g;print(f'  {n_} {z["widths"][w]} bit: r {q:.5f}, energy ratio {t:.4f}, relative rms {np.sqrt(((u[:,w]-v[:,w])**2).sum()/(v[:,w]**2).sum()):.4f}','' if g else 'MISS')
    print('REPLAY181 PARITY','PASS' if ok else 'FAIL');sys.exit(0 if ok else 1)
def tiny181(out=None):
    """random 32-layer model of width 48 in double, two layers priced at once, widths 2 and 4. (1) S1 and I = price164h.py's own functions on the same rows; (2) st_P0 = central difference of each piece's log p with the law put into ONE head by grad194.step (another program: it steps matrix and queue with a, b, c); (3) st_F = that program's loss carried through time, at every alf"""
    global HOR,PB,SS,W,ScanW,CUM;import price164h as Z;from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as Mo,Qwen3_5TextConfig as Cf;fp64();torch.manual_seed(1);G.dev='cpu';G.CL=299;c=Cf(vocab_size=300,hidden_size=48,intermediate_size=64,num_hidden_layers=32,num_attention_heads=2,num_key_value_heads=1,head_dim=256);c._attn_implementation='sdpa';md=Mo(c).double()
    with torch.no_grad():
        md.lm_head.weight.mul_(8)
        for l in md.model.layers:
            if hasattr(l,'linear_attn'): l.linear_attn.A_log.sub_(6)      # heads that keep content for 60 writes and more; as drawn they forget within a few
    G.AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a,**k:md);m=install();C.const=Q.Const(dev='cpu');C.const.z={a:b.double() for a,b in C.const.z.items()};PB,HOR,SS,W,CUM,j=(0,40,128,256),256,[384],(2,4),128,9;C.only={j,20};js=[j,20];rn=np.random.default_rng(0);X=[dict(rid=f'r{i}',prompt_ids=rn.integers(0,298,(37,61)[i]).tolist(),hist=rn.integers(0,298,(700,640)[i]).tolist(),meta={}) for i in(0,1)];t0=time.time();kv=globals()['HK'];o=batch181(m,X,0);print(f'replay {time.time()-t0:.0f} s, N',o['N'][:,0].round(3).tolist(),flush=True)
    # 1
    Z.HOR,Z.PB,Z.SS,Z.W,Z.KREF,Z.KVC=128,(0,40,128),SS,W,KREF,KVC;Z.C.only,Z.C.const,Z.C.ia={j,20},C.const,C.ia;assert kv==Z.HK
    G.fw=Z.fw;AF['sdpa']=Z.attn;Z.prefix(m,X);Z.C.lab=None;N=Z.window(m,True,0);G.fw=fw;AF['sdpa']=attn;rel=lambda a,b:float(np.abs(a-b).max()/np.abs(b).max());y={a:b[:,js].numpy() for a,b in Z.C.st.items()}
    a=[rel(o['N'][:,0,:2].sum(-1),N),rel(o['st_P'][:,0,js][...,:2,3].sum(-1)+o['st_C'][:,0,js][...,:2].sum(-1),y['S1w'].sum(-1)),rel(o['st_H'][:,0,js][...,-1,9],y['I'][...,1])];print('against price164h.py (window 128): log p, S1, I after the cut: relative difference',[f'{v:.1e}' for v in a],flush=True);assert max(a)<1e-5
    # 2
    keep=ScanW;law={}
    def scan(q,k,v,g,be,S,jj):
        if jj!=j: return keep.apply(q,k,v,g,be,S,jj)
        n=len(S);P=torch.zeros(n,8,K,dtype=S.dtype);U=torch.zeros(n,8,V,dtype=S.dtype);co=torch.zeros(3,n,dtype=S.dtype);ot=[]
        for (i,r),e in law.items(): co[i,r]=e
        for t in range(len(q)): S,P,U,y=G.step(S,P,U,q[t],k[t],v[t],g[t],be[t],*co);ot.append(y)
        return torch.stack(ot)
    prefix(m,X);ScanW=types.SimpleNamespace(apply=scan);worst=0
    pb=PB
    for ip,(a,b) in enumerate(zip(pb,pb[1:])):
        HOR=-(-b//128)*128;PB=(0,HOR);C.piece,C.lab,C.off,C.frz=(a,b),None,{},True;law.clear();n0=window(m,False,0);assert rel(n0,o['N'][:,0,ip])<1e-9
        for r,h,i in((0,3,0),(0,3,1),(0,3,2),(1,20,0),(1,20,1),(1,20,2)):
            v=[]
            for e in(1e-5,-1e-5): law.clear();law[i,r*32+h]=e;v.append(window(m,False,0)[r])
            f=(v[0]-v[1])/2e-5;g=float(o['st_P0'][r,0,j,h,ip,i]);worst=max(worst,abs(f/g-1));print(f'  text {r} head {h} piece {a}-{b} one unit of {("old content","erase","new content")[i]}: projection {g:+.6e}, central difference {f:+.6e}',flush=True)
    ScanW=keep;C.frz=False;PB=pb;HOR=PB[-1];print('worst',f'{worst:.1e}');assert worst<1e-4
    # 3
    q,k,v,g,be=JOB[j]['x'];e=[]
    def run(al):
        S=JOB[j]['S'];n=len(S);P=torch.zeros(n,8,K,dtype=S.dtype);U=torch.zeros(n,8,V,dtype=S.dtype);z=torch.zeros(n,dtype=S.dtype);ot=[]
        for t in range(len(q)): S,P,U,y=G.step(S,P,U,q[t],k[t],v[t],g[t],be[t],z+al,z,z);ot.append(y)
        return torch.stack(ot)
    b0=run(0.)
    for ia,al in enumerate(ALF):
        y=run(al)-b0;w=torch.stack([(y[:len(JOB[j]['do'][p])]*JOB[j]['do'][p]).sum((0,2)) for p in range(3)],-1).view(2,32,3).numpy();e.append(rel(o['st_F'][:,0,j][...,ia],w))
    s1=o['st_F'][:,0,j,...,0]/ALF[0];print('loss carried through time against grad194.step at every alf',[f'{v:.1e}' for v in e],'; st_F / alf at the smallest alf against st_P0',f"{rel(s1,o['st_P0'][:,0,j,...,0]):.1e}",'; at the largest, share of the straight line',round(float(np.abs(o['st_F'][:,0,j,...,-1]).sum()/np.abs(ALF[-1]*o['st_P0'][:,0,j,...,0]).sum()),3));assert max(e)<1e-5
    if out: save(out,[o],X,seed=0,spec='tiny',label=LAB);print('written',out)
    print('REPLAY181 TINY PASS')
if _n=='__main__': main181()
