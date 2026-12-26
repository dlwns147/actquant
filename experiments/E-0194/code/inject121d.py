"""inject121.py (step 121): inject111's injection (the price's own error trajectories, closed loop on the EXACT run's inputs, put into the exact run at a factor f) on step 116's puzzle texts, window s .. s + 2,047 holding the whole answer; which heads get errors, at which widths, and the conversion at s (fc) and the later writes (fw) have factors of their own.
Rows of one text (one batch): see ROWS. 'kvl' = damaged run's own K, V rounded again; 'stl' = the deployed state codec itself on the damaged run's own inputs (no injection: the real switch at s), with kvl.
OUT.npz: lo [text, row, HOR] = log-odds of the text's own next token (uncapped, double), kl [text, row, HOR]; row names, bits, mask, s, rids
The window of a text stops at the 128-block that holds its last answer token (NaN behind).
usage: inject121.py OUT.npz SPEC LO HI | env S (the spec's switch), HOR 2048, CHK 1 (smoke: float noise, f = 0 bit for bit, stl with 8-bit... see say())"""
import os,sys,json,time
import numpy as np,torch,inject111 as J
P,Q,G,C,X=J.P,J.Q,J.G,J.C,J.X;A=J.A;CHK=os.environ.get('CHK')=='1';D_=A+'E-0194/'
def rows():
    z=np.load(D_+'q117.npz');m={'55':z['q55'],'57':z['q57'],'all':np.ones((24,32),bool)};m['no55']=~m['55'];m={k:np.asarray(v).reshape(24,32) for k,v in m.items()};b=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(A+f,map_location='cpu',weights_only=False)['plan'])
    B=dict(I7=b('E-0194/I7.pt'),HX=b('E-0183/plans/HX1017.pt'));R=[('zero','I7','all',0,0,0,0)]
    R+=[(f'I7_{k}_{f}','I7',k,f,f,0,0) for k in('all','55','57') for f in(.25,.5,1.)]+[('I7_55_conv','I7','55',1.,0,0,0),('I7_55_write','I7','55',0,1.,0,0),('I7_no55_1','I7','no55',1.,1.,0,0)]+[(f'HX_{k}_1','HX',k,1.,1.,0,0) for k in('all','55','57')]+[('I7_live','I7','all',0,0,1,1),('HX_live','HX','all',0,0,1,1),('zero2','HX','all',0,0,0,0)]
    W=np.array(P.W);f=lambda i:np.stack([r[i]*m[r[2]] for r in R]).astype(np.float32);return [r[0] for r in R],f(3),f(4),np.stack([np.searchsorted(W,B[r[1]]) for r in R]),np.array([r[5] for r in R],bool),np.array([r[6] for r in R],bool)
SW=J.SW
def scan(q,k,v,g,be,S,j):
    if X.mode=='rec': X.x[j]=(k,v,g,be)
    if X.mode!='inj': return SW.apply(q,k,v,g,be,S,j)
    k0,v0,g0,b0=X.x[j];S0=X.S[j];n=len(S0);h=torch.arange(32,device=S.device);cc=C.const.rows(j,h.repeat(n//32));c=Q.sel(cc,P.W);t0=X.tt.repeat_interleave(32);wid=X.wid[:,j];ix=(wid*n+X.ti[:,None]*32+h).flatten();e_=lambda y:y[:,j].flatten()[:,None,None].to(S);fc,fw=e_(X.fc),e_(X.fw);o=torch.empty_like(v);z=lambda m:torch.zeros(m,8,128,device=S.device,dtype=S.dtype)
    M=P.narrow(S0,c,t0-1);p,u=z(n),z(n);S=S+fc*(M-S0).flatten(0,1)[ix]
    L=torch.nonzero(X.stl).flatten();lv=len(L)>0
    if lv:
        i=(L[:,None]*32+h).flatten();w=wid[L].flatten();a=torch.arange(len(i),device=S.device);cl=Q.sel(C.const.rows(j,h.repeat(len(L))),P.W);tl=X.tt[X.ti[L]].repeat_interleave(32);Ml=P.narrow(S0[(X.ti[L][:,None]*32+h).flatten()],cl,tl-1);S[i]=Ml[w,a];M=torch.cat([M,Ml],1);p,u=z(n+len(i)),z(n+len(i));c=Q.sel(C.const.rows(j,h.repeat(n//32+len(L))),P.W);t0=torch.cat([t0,tl])      # exact rows and live rows in ONE coding call
    j2=lambda y0,y:torch.cat([y0,y[i]]) if lv else y0
    for t in range(len(q)):
        M,p,u,e,_,qe=Q.write(M,p,u,j2(k0[t],k[t]),j2(v0[t],v[t]),j2(g0[t],g[t]),j2(b0[t],be[t]),t0+t,P.W,c);S=P.adv(S,k[t],v[t],g[t],be[t]);o[t]=(q[t][:,None]@S)[:,0];S=S+fw*(e+qe)[:,:n].flatten(0,1)[ix]
        if lv: S[i]=M[:,n:][w,a]+p[n:].transpose(1,2)@u[n:]
    return o
@torch.no_grad()
def inject(m,x,T):
    nm,fc,fw,wid,kvl,stl=T;n,R=len(x),len(nm);d=G.dev;y=lambda a:torch.as_tensor(a,device=d).repeat(n,*[1]*(np.ndim(a)-1));X.fc,X.fw,X.wid,X.live,X.stl=y(fc),y(fw),y(wid),y(kvl),y(stl);X.fac=X.fc;X.ti=torch.arange(n,device=d).repeat_interleave(R);k=C.pS,C.ptail,C.first;a,b=J.Rep(C.pS),J.Rep(C.ptail);a.st,b.st=1,0;C.pS,C.ptail,C.first=a,b,C.first[X.ti];X.mode='inj';X.cap={}
    C.mode='win';m.eval();s=P.SS[0];I=torch.tensor([P.ids(z)[s:s+P.HOR] for z in x],device=d)[X.ti];Y=torch.tensor([P.ids(z)[s+1:s+P.HOR+1] for z in x],device=d);h=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=(s+torch.arange(P.HOR,device=d)).expand(len(I),-1),use_cache=False).last_hidden_state;X.mode=None;C.pS,C.ptail,C.first=k;h=h.view(n,R,P.HOR,-1)
    lo=torch.empty(n,R,P.HOR,dtype=torch.float64,device=d);kl=lo.clone()
    for i in range(n):
        for a in range(0,P.HOR,32):
            l0=J.lp(m,h[i,0,a:a+32]);p=l0.exp();yy=Y[i,a:a+32,None]
            for r in range(R): l=J.lp(m,h[i,r,a:a+32]);kl[i,r,a:a+32]=(p*(l0-l)).sum(-1);lo[i,r,a:a+32]=(l.gather(1,yy)-l.scatter(1,yy,-torch.inf).logsumexp(-1,True))[:,0]
    e=max(float((lambda l,q:(l.exp()*(l-q)).sum(-1))(J.lp(m,X.w0[i,a:a+32]),J.lp(m,h[i,0,a:a+32])).max()) for i in range(n) for a in range(0,P.HOR,32));return lo.cpu().numpy(),kl.cpu().numpy(),e
def main():
    HM=P.HOR;out,sp,lo,hi=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);assert len(P.SS)==1 and P.KREF==3 and P.KVC=='KIVI';P.ScanW.apply=scan;T=rows();x=P.rows(sp,'-')[lo:hi];print('texts',[t['rid'] for t in x],'rows',T[0],flush=True);m=P.install();C.const=Q.Const();O=[];bad=[]
    for i,t in enumerate(x):
        t0=time.time();C.cap=None;P.HOR=min(HM,-(-(len(t['prompt_ids'])+t['meta']['end']-P.SS[0])//128)*128);P.PB=tuple(z for z in(0,64,256,1024) if z<P.HOR)+(P.HOR,);P.prefix(m,[t]);assert len(C.rows)==1,'too short';C.off,C.lab,C.frz={},None,False;X.w0=J.exact(m);a,k,e=inject(m,[t],T);O.append(tuple(np.pad(y,((0,0),(0,0),(0,HM-P.HOR)),constant_values=np.nan) for y in(a,k)));z=abs(a[0,-1]-a[0,0]).max();ok=e<1e-6 and k[0,-1].max()<1e-6 and np.isfinite(a).all();bad+=[] if ok else [t['rid']];print(('PASS' if ok else 'FAIL'),i,t['rid'],f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB, largest KL row zero against exact run {e:.1e}, zero2 against zero {k[0,-1].max():.1e} (log-odds {z:.1e}); KL x 1000',dict(zip(T[0],(1e3*k[0].mean(-1)).round(2).tolist())),flush=True)
        np.savez(out+'.tmp.npz',lo=np.concatenate([a for a,_ in O]).astype(np.float32),kl=np.concatenate([k for _,k in O]).astype(np.float32),names=T[0],rids=[t['rid'] for t in x[:i+1]],s=P.SS[0],hor=HM,ok=not bad);os.replace(out+'.tmp.npz',out)
    print('ALL CHECKS PASS' if not bad else f'FAIL {bad}');assert not bad
if __name__=='__main__': main()
