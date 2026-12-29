"""kl278.py OUT LO HI: step 278, own names end in _278 (a compiled kernel of price271f looked up one of ours by name and died, r3662); MEASURED KL(exact state || row) of the next-token law over 2,048 given tokens after a cut at 4,224; one text, 8 rows side by side, KV 4 bit in all:
 R exact | W X's end widths by the deployed write (closed loop, queue) | D25 D10 K25 C25 rnd: heads removed / kept to r key directions, NO rounding | WD = W and D25 together
A removed head reads 0; rank: state and later keys projected (bases p277_fit.npz). Row R must give 0 against a second exact row by construction (row 0 is the reference; the check row is W with widths off in no text: see ZERO)"""
import os,sys;OUT,LO,HI=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);sys.argv=sys.argv[:1];HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE)
t=open(os.path.join(HERE,'price271f.py')).read();a="if __name__=='__main__':\n    if A_[0]=='bench'";exec(compile(t[:t.index(a)],'price271f(278)','exec'),globals())
import numpy as np
z_278=np.load('out/f/p278_sets.npz');names=z_278['names'].tolist();CF_278=dict(zip(names,z_278['cfg'].reshape(-1,24,32)));wi_278=torch.tensor([W.index(int(x)) for x in z_278['w']],device='cuda').view(24,32);ROW=['R','ZERO','W','WD','D25','D10','K25','C25','rnd'];NR=len(ROW)
f_278=np.load('out/f/p277_fit.npz');g_278=lambda k:torch.tensor(f_278[k],device='cuda',dtype=torch.float64);tr_278=lambda m:m/m.diagonal(dim1=-1,dim2=-2).sum(-1)[...,None,None];ev_278=torch.linalg.eigh(tr_278(g_278('kk'))+tr_278(g_278('qq')))[1].flip(-1);od_278=g_278('co2').argsort(-1,descending=True);co_278=torch.zeros_like(ev_278).scatter_(2,od_278[:,:,None,:],1.)
def proj_278(c,b,j):
    P=torch.eye(K,device='cuda').repeat(32,1,1)
    for h in range(32):
        k=int(c[j,h])
        if k==4: P[h]=0
        elif k: r=(96,64,32)[k-1];u=b[j,h,:,:r];P[h]=(u@u.T).float()
    return P
def scan_278(q,k,v,g_278,be,S,j):
    T=len(q);E=torch.eye(K,device='cuda').repeat(32,1,1);Ps={n:proj_278(CF_278[n],co_278 if n[0]=='C' else ev_278,j) for n in names};PP=torch.cat([Ps.get(n,E) for n in ROW]);S=PP@S;o=torch.empty_like(v);ix=torch.cat([torch.arange(ROW.index(n)*32,ROW.index(n)*32+32,device='cuda') for n in('W','WD')]);keep_=torch.ones(64,1,device='cuda');keep_[32:]=torch.tensor(CF_278['D25'][j]!=4,device='cuda').float()[:,None]
    c=Q.sel(C.const.rows(j,torch.arange(32,device='cuda').repeat(2)),W);cc=(c['w'],c['psi'],c['U'],c['h'].to(S.dtype),c['a']);t0=C.tt[:2].repeat_interleave(32);s0=C.pS[j][ix].clone();M=narrow(s0,c,t0-1);P=torch.zeros(64,8,K,device='cuda');U=P.clone();sel=wi_278[j].repeat(2);ar=torch.arange(64,device='cuda');zz=torch.zeros(64,V,device='cuda')
    for t in range(T):
        S=adv(S,mv(PP,k[t]),v[t],g_278[t],be[t]);o[t]=vm(q[t],S)
        kk,vv,gg,bb,qq=k[t][ix],v[t][ix],g_278[t][ix],be[t][ix],q[t][ix]
        _,oo,alt,e0,dl,G_,Cc,U5,AE,Qe,P,U=pre(M,P,U,s0,qq,kk,vv,gg,bb,zz,t0+t,*cc);M=torch.where(rsr(e0,dl,G_,Cc,U5),alt,oo).view(len(W),64,K,V);D_=M[sel,ar];o[t,ix]=keep_*(vm(qq,D_)+vm(mv(P,qq),U))
    return o
class ScanW: apply=staticmethod(scan_278)
A=rows('r104_0,r104_1','E')[LO:HI];SS[:]=[4224];m=install();C.const=Q.Const();res=[];rid=[]
for x in A:
    prefix(m,[x]);assert len(C.rows)==1;C.rows=C.rows*NR;rp=lambda y,d:y.repeat_interleave(NR,d);C.first,C.tt=rp(C.first,0),rp(C.tt,0);C.pS={j:y.repeat(NR,1,1) for j,y in C.pS.items()};C.ptail={j:rp(y,0) for j,y in C.ptail.items()};C.past={l:[rp(y,1) for y in p] for l,p in C.past.items()};C.sg={};t1=time.time();s=C.rows[0][1];I=torch.tensor(ids(x)[s:s+HOR],device='cuda').repeat(NR,1);C.mode='win';m.eval()
    with torch.no_grad():
        y=m.model(inputs_embeds=m.model.embed_tokens(I),position_ids=(s+torch.arange(HOR,device='cuda')).repeat(NR,1),use_cache=False).last_hidden_state;o=[]
        for a in range(0,HOR,64): l=torch.log_softmax(m.lm_head(y[:,a:a+64]).float(),-1);o.append((l[:1].exp()*(l[:1]-l)).sum(-1))
    k=torch.cat(o,1).cpu().numpy();res.append(k);rid.append(x['rid']);print(x['rid'],f'{time.time()-t1:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB KL m nats a token',{n:round(1e3*float(v),2) for n,v in zip(ROW,k.mean(1))},flush=True);np.savez(OUT,kl=np.stack(res),rows=ROW,rids=rid)
print('ok278')
