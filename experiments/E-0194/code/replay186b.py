"""replay186b.py = replay186.py, but a variant with x > 0 whose state overflows is written as NaN (= unusable, never chosen) instead of ending the run (r2911). replay186.py (step 186): damage of a state head under EVERY (width, extra forgetting) pair, IN CLOSED LOOP: before every write the stored matrix is scaled by 1 + x (as the deployed driver does: column scales, codes unchanged, queue of 8 left alone), the codec then runs on what it left, so rounding noise is carried and damped by the loss itself (score181.py froze it)
  texts, cut, reference KV, exact trajectory, adjoint: replay181.py (read at run time). Write constants P75_const = the original's own law, so x = 0 is 'the original's forgetting held'
  D label draws of the whole window (2,048 tokens) give D gradients; effect of a head = sum over the tokens of <error in what is read, gradient of the read> (first order, all heads by themselves); damage = 1/2 E effect^2 = local KL of the whole window, nats
OUT.npz  s [text, 24, 32, VAR, D] effect; en [text, 24, 32, VAR] sum of squared read error; lg [text, 24, 32] mean of log g a write (native forgetting); W, X (VAR = W x X, X fastest); N, rids, plen, s0, seeds
usage  replay186.py OUT.npz SPEC[,SPEC] SET LO HI | check OUT.npz P164H.npz (x = 0, draw 0 against price164h's S1 of the same text at batch 1)
env    S 1152, WX "2,3,4,6", XX "0,-1e-3,-3e-3,-1e-2,-3e-2,1e-3", ND 4, T (tokens, 2048)"""
import os,sys,time
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE);TT_=int(os.environ.get('T') or 2048);os.environ['PB']=f'0,{TT_}';os.environ.setdefault('S','1152')
_n186=__name__;_s=open(os.path.join(HERE,'replay181.py')).read();_i=_s.rindex("if _n=='__main__'");__name__='r181';exec(compile(_s[:_i],'replay181(186)','exec'),globals());__name__=_n186
WX=[int(a) for a in (os.environ.get('WX') or '2,3,4,6').split(',')];XX=[float(a) for a in (os.environ.get('XX') or '0,-1e-3,-3e-3,-1e-2,-3e-2,1e-3').split(',')];ND=int(os.environ.get('ND') or 4);VW=[w for w in WX for _ in XX];VX=[x for _ in WX for x in XX]
@torch.no_grad()
def closed(R):
    js=sorted(JOB);T=JOB[js[0]]['n'];n=len(js)*R*32;dev=G.dev;x2=Q.x2;nv=len(VW);J=lambda f:torch.cat([f(JOB[j]) for j in js],1)
    q,k,v,g,be=(J(lambda z:z['x'][i]) for i in range(5));do=torch.stack([J(lambda z:z['do'][d]) for d in range(ND)],-1);hd=torch.arange(32,device=dev).repeat(R);cs=[C.const.rows(j,hd) for j in js];c={a:torch.cat([y[a] for y in cs],1 if a in 'ha' else 0) for a in cs[0]};c=Q.sel(c,VW)
    tt=C.tt.repeat_interleave(32).repeat(len(js));S=torch.cat([JOB[j]['S'] for j in js]).to(dev);dt=S.dtype;xs=torch.tensor(VX,device=dev,dtype=dt)[:,None,None,None]
    d0=Q.phase(tt-1,c['psi']);base={w:Q.enc(S,w,c['w'],d0)[0].to(dt) for w in WX};M=torch.stack([base[w] for w in VW]);P=torch.zeros(n,8,K,device=dev,dtype=dt);U=torch.zeros(n,8,V,device=dev,dtype=dt)
    s=torch.zeros(nv,n,ND,device=dev,dtype=torch.float64);en=torch.zeros(nv,n,device=dev,dtype=torch.float64)
    for t in range(T):
        qt,kt,vt,gt,bt=(y[t].to(dev) for y in(q,k,v,g,be));M=M*(1+xs);qk=((qt*kt).sum(1)*bt)
        rd=lambda A:(qt[:,None]@A)[...,0,:]-qk[:,None]*(kt[:,None]@A)[...,0,:]      # what the head reads from matrix A, before its gate
        e=gt[:,None]*(rd(M)+rd(P.transpose(1,2)@U-S)[None]);en+=e.square().sum(-1,dtype=torch.float64);s+=torch.einsum('vno,nod->vnd',e.double(),do[t].to(dev).double())
        M,P,U,*_=Q.write(M,P,U,kt,vt,gt,bt,tt+t,VW,c);S=adv(S,kt,vt,gt,bt)
    f=lambda y:y.view(nv,len(js),R,32,*y.shape[2:]).permute(2,1,3,0,*range(4,y.dim()+2)).cpu().numpy()
    return f(s),f(en),J(lambda z:z['x'][3]).float().clamp_min(1e-30).log().mean(0).view(len(js),R,32).transpose(0,1).cpu().numpy()
def main186():
    a=sys.argv[1:]
    if a[0]=='check': return check186(*a[1:])
    chk();out,sp,st,lo,hi=a[:5];A=rows(sp,st);X=A[int(lo):int(hi)];assert X and all(valid(x,s_) for x in X for s_ in SS) and len(SS)==1;print('texts',len(A),'taken',len(X),'cut',SS,'window',HOR,'variants',len(VW),'draws',ND,flush=True);m=install();C.const=Q.Const(os.environ.get('CONST') or None);o=[]
    for i,x in enumerate(X):
        t0=time.time();torch.cuda.reset_peak_memory_stats();prefix(m,[x]);JOB.clear();N=[]
        for d in range(ND): C.piece,C.ip,C.lab=(0,HOR),d,None;N.append(window(m,True,d)[0])
        C.st=C.kv=C.past=C.pS=None;torch.cuda.empty_cache();t1=time.time();s,en,lg=closed(1);bad=~np.isfinite(s[0]).all(-1);assert not bad[...,[i for i,x_ in enumerate(VX) if x_<=0]].any();print('not finite (stored content grows without bound), head x variant:',int(bad.sum()),'heads',int(bad.any(-1).sum()),flush=True);s[0][bad]=np.nan;o.append((s[0],en[0],lg[0],N));z=np.nansum((s[0]**2).mean(-1),(0,1))/2
        print(i,x['rid'],f'gradients {t1-t0:.0f} s, codec {time.time()-t1:.0f} s, peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB, N {np.round(N,1).tolist()} damage, sum over heads, by width (rows) and x',z.reshape(len(WX),-1).round(2).tolist(),flush=True)
        np.savez(out+'.tmp.npz',s=np.stack([y[0] for y in o]).astype(np.float32),en=np.stack([y[1] for y in o]).astype(np.float32),lg=np.stack([y[2] for y in o]),N=np.array([y[3] for y in o]),rids=[y['rid'] for y in X[:i+1]],plen=[len(y['prompt_ids']) for y in X[:i+1]],s0=SS,W=WX,X=XX,T=HOR);os.replace(out+'.tmp.npz',out)
    print('ok')
def check186(f,ref):
    z,y=np.load(f),np.load(ref);r=y['rids'].tolist().index(z['rids'][0]);b=y['s'].tolist().index(int(z['s0'][0]));W0=y['widths'].tolist();ok=int(z['T'])==int(y['hor']);x0=z['X'].tolist().index(0.);print('N',z['N'][0,0],y['N'][r,b])
    for i,w in enumerate(z['W'].tolist()): u=z['s'][0,:,:,i*len(z['X'])+x0,0].ravel();v=y['st_S1r'][r,b][:,:,W0.index(w)].sum(-1).ravel() if 'st_S1r' in y.files else y['st_S1'][r,b][:,:,W0.index(w)].ravel();c=np.corrcoef(u,v)[0,1];e=(u**2).sum()/(v**2).sum();g=c>.98 and abs(e-1)<.1;ok&=g;print(f'{w} bit: r {c:.5f} energy {e:.4f}','' if g else 'MISS')
    print('REPLAY186 PARITY','PASS' if ok else 'FAIL');sys.exit(0 if ok else 1)
if __name__=='__main__': main186()
