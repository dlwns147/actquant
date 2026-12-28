"""law207.py OUT [heads] [writes] (container, 1 GPU; run207l.sh): write-correction constants b, c a head for every (bits, K), K = 0, 2, 4, by the recipe of arm X's (law39.py const, mkcmp.py; a = 0), on the two recorded texts of rec200/ (257 writes each), closed loop: every head's matrix and queue run on what they themselves stored; plain torch reference ref207.py (quad phase at 2 bit, RSR, FP8 queue)
  pass 0  constants 0 -> law a, b, c of a write (least squares of the write error on (old matrix, erase, entry), writes >= 16, both texts pooled)   pass 1  mkcmp.command   pass 2  mkcmp.second; measured once more with pass 2
  K = 8   fitted beside as the check of this procedure against U{w}z (arm X's, fitted by the engine on 48 other rows); V207_cmp.npz takes U{w}z itself there, bit for bit
  Xref    K = 8 with U{w}z, the same texts: arm X's own numbers for the norm count
Out: OUT (npz: law, constants, read error, largest norm of the stored state against the exact one, a pass) and out/coef/V207_cmp.npz (W, K, bh, ch [W, K, 24, 32], kap, tau); on file with other content: refused. Prints, a (bits, K): |b|, |c| before / after, read error, heads whose norm goes over 1.5 x the exact one"""
import os,sys,time,numpy as np,torch,ref207 as R;torch.set_grad_enabled(False)
A='/SSD/actquant_rloop/';CO=A+'E-0191/out/coef/';KS=(0,2,4,8);WS=(8,6,4,3,2);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');RP,RD,MK=R.RP,R.RD,R.MK
out=sys.argv[1];every=int(sys.argv[2]) if len(sys.argv)>2 else 768;Tm=int(sys.argv[3]) if len(sys.argv)>3 else 10**9;full=every==768 and Tm==10**9
texts=[torch.load(f'{A}E-0194/rec200/rec_cal_01.jsonl.rec_{x}_R0.pt',map_location='cpu',weights_only=False,mmap=True) for x in('d2001S','d2006S')]
hs=[(j,h) for j in range(24) for h in range(32)][::768//every];nh=len(hs);jj,hh=[j for j,_ in hs],[h for _,h in hs];G=len(KS)+1;n=nh*G;rep=lambda x:x.repeat(G,*[1]*(x.dim()-1))      # groups: K = 0, 2, 4, 8, Xref
Kq=torch.tensor([*KS,8],device=dev).repeat_interleave(nh);UT=torch.tensor(np.load(A+'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]);U=rep(torch.stack([UT[j,h,:,:8] for j,h in hs]).to(dev).float());cod=RD.CodecD(dev);psi=rep(cod.psi(hs,dev))
assert all(np.array_equal(np.asarray(texts[0]['layers'][j]['w']),np.asarray(t['layers'][j]['w'])) for t in texts for j in range(24));w=rep(torch.stack([texts[0]['layers'][j]['w'][h] for j,h in hs]).to(dev))
def start(t):
    ini=lambda f:torch.stack([f(t['init'][j],h) for j,h in hs]).to(dev);dq=lambda a,b:ini(lambda q,h:q[a][:,h].view(torch.float8_e4m3fn).float()*q[b][:,h][...,None]);O=ini(lambda q,h:q['O0'][h]).float();P,Q=dq('qp','qps'),dq('qv','qvs');S=R.read(O,P,Q);return S,*R.lower(rep(O),rep(P),rep(Q),Kq)
def run(bw,h):
    """h [n, 3] -> gram [texts, n, 4, 4], read error, largest norm ratio, guard share"""
    bits=torch.full((n,),bw,device=dev);gr=[];rd=[];mx=torch.zeros(n,device=dev);hit=0;N=0
    for t in texts:
        I=RP.prep(t['inputs'],hs,t['Hk'],t['H'],dev,t['layers'][0]['l2']);S,O,P,Q=start(t);T0=t['init'][0]['TT0'];g_=torch.zeros(n,4,4,dtype=torch.float64,device=dev);r=torch.zeros(2,n,dtype=torch.float64,device=dev)
        for i in range(min(t['T'],Tm)):
            k,v,g,be=(I[z][i] for z in('k','v','a','b'));S,_=RP.gdn(S,k,v,g,be);k,v,g,be=map(rep,(k,v,g,be));M0=O
            O,P,Q,A_,E,T,ht=R.write(cod,M0,P,Q,Kq,k,v,g,be,bits,w,torch.full((n,),T0+i,device=dev),psi,h,U);hit=hit+ht.double();N+=1
            if i>=16: g_+=R.gram(M0,A_-M0,E,O-T)
            Y=R.read(O,P,Q);Sx=rep(S);X=Y-Sx;q=rep(I['q'][min(i+1,t['T']-1)]);r[0]+=torch.einsum('nk,nkv->nv',q,X).pow(2).sum(1);r[1]+=torch.einsum('nk,nkv->nv',q,Sx).pow(2).sum(1);mx=torch.maximum(mx,torch.nan_to_num(Y.norm(dim=(1,2))/Sx.norm(dim=(1,2)).clamp_min(1e-15),nan=9e9,posinf=9e9))
        gr.append(g_.cpu().numpy());rd.append((r[0]/r[1].clamp_min(1e-300)).cpu().numpy())
    return np.stack(gr),np.stack(rd).mean(0),mx.cpu().numpy(),(hit/N).cpu().numpy()
lim=np.array([-.5,-1,-1]),np.array([.02,.5,.5]);sv=dict(heads=np.array(hs),W=np.array(WS),K=np.array([*KS,8]));B=np.zeros((len(WS),len(KS),24,32));Cc=B.copy();worst={}
for iw,bw in enumerate(WS):
    t0=time.time();z=np.load(CO+f'U{bw}z_cmp.npz');assert (float(z['kap']),float(z['tau']))==(.5,.05) and not z['ah'].any();X=np.stack([z[k][jj,hh] for k in('ah','bh','ch')],-1)
    con=lambda h:torch.tensor(np.concatenate([h,X]),dtype=torch.float32,device=dev);m=nh*len(KS);h0=np.zeros((m,3));g0,r0,x0,_=run(bw,con(h0));l0,o0=MK.fit(g0.sum(0)[:m]);l0=np.clip(l0,*lim);bad=((l0<=lim[0])|(l0>=lim[1])).any(-1)|~o0
    h1=np.stack(MK.command(*np.moveaxis(l0,-1,0),soft=MK.SOFT),-1);h1[...,0]=0;h1[bad]=0;g1,r1,x1,_=run(bw,con(h1));l1,o1=MK.fit(g1.sum(0)[:m]);bad|=~o1
    h2=np.stack(MK.second([(h0,l0),(h1,l1)]),-1);h2[...,0]=0;h2[bad]=0;g2,r2,x2,hit=run(bw,con(h2));l2,_=MK.fit(g2.sum(0));t2=[MK.fit(g0[i][:m])[0] for i in(0,1)]
    for i,k in enumerate([*KS,'8 = Xref']):
        s=slice(i*nh,(i+1)*nh);big=np.nonzero(x2[s]>1.5)[0];worst[bw,k]=[32*jj[q]+hh[q] for q in big];a=np.abs
        o=f"{bw} bit K {k}: "+(f"median |b| |c| no correction {np.median(a(l0[s]),0)[1:].round(4)} -> " if i<4 else '')+f"{np.median(a(l2[s]),0)[1:].round(4)}; read error a head, median {np.median(r0[s]):.5f} -> {np.median(r2[s]):.5f}; norm > 1.5 x exact: {int((x0[s]>1.5).sum())} -> {len(big)} heads {worst[bw,k][:24]}; brake {hit[s].mean():.4f}"
        if i<4:
            o+=f"; no correction (bad fit) {int(bad[s].sum())}; b, c of the two texts apart r = {[round(float(np.corrcoef(np.clip(t2[0][s][:,q],-1,1),np.clip(t2[1][s][:,q],-1,1))[0,1]),3) for q in(1,2)]}"
            B[iw,i,jj,hh],Cc[iw,i,jj,hh]=h2[s][:,1],h2[s][:,2]
        if i==3: o+=f"; CHECK against U{bw}z: r = {[round(float(np.corrcoef(h2[s][:,q],X[:,q])[0,1]),3) for q in(1,2)]}, median distance {np.median(a(h2[s]-X),0)[1:].round(4)}"
        print(o,flush=True)
    for nm,x in(('law0',l0),('law1',l1),('law2',l2),('h1',h1),('h2',h2),('read0',r0),('read2',r2),('norm0',x0),('norm2',x2),('hit',hit),('bad',bad)): sv[f'{bw}|{nm}']=x
    B[iw,3],Cc[iw,3]=z['bh'],z['ch'];print(f'   {bw} bit: {time.time()-t0:.0f} s, card peak {torch.cuda.max_memory_allocated()/2**30 if dev.type=="cuda" else 0:.1f} GiB',flush=True)
sv.update(bh=B,ch=Cc);np.savez(out,**sv)
if full:
    f=CO+'V207_cmp.npz';d=dict(W=np.array(WS),K=np.array(KS),bh=B,ch=Cc,kap=np.array(.5),tau=np.array(.05),texts=np.array(['d2001S','d2006S']))
    if os.path.exists(f): q=np.load(f);assert all(np.array_equal(q[k],d[k]) for k in d),(f,'on file with other content: not replaced')
    else: np.savez(f+'.tmp.npz',**d);os.replace(f+'.tmp.npz',f)
    assert np.isfinite(B).all() and np.isfinite(Cc).all();print('constants ->',f)
print('GATE (caller): heads over 1.5 x at 2 bit K 0:',len(worst[2,0]),worst[2,0],'; arm X at 2 bit K 8:',len(worst[2,'8 = Xref']));print('law207 done',flush=True)
