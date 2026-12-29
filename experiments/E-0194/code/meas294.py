"""meas294.py OUT.npz PLANS.npz SPEC[,SPEC] SET LO HI [CHUNK=48] (step 294): the KL to price293's teacher (exact state, KV 4 bit, same tokens) of whole plans, each held for a window [s, s + 2048) after a conversion at s, the deployed codec in closed loop (price293.measure; check D of step 293 is the same call)
PLANS.npz: s [P, 768], k [P, 64], names [P]. Env S = the windows. A window's plans run CHUNK at a time in one batch. Goes on after the texts in OUT.npz. OUT: kl [text, s, P] nats a window, NaN where the text is too short"""
import os,sys,time;A_=sys.argv[1:];sys.argv=[sys.argv[0],'x']
import price293 as P,numpy as np,torch
B,C,G,Q=P.B,P.C,P.G,P.Q
def main():
    B.chk();out,pl,sp,st,lo,hi=A_[:6];ch=int(A_[6]) if len(A_)>6 else 48;z=np.load(pl);s,k=z['s'].astype(int),z['k'].astype(int);n=len(s);assert s.shape==(n,768) and k.shape==(n,64) and set(np.unique(s))<=set(P.W) and set(np.unique(k))<={2,3,4};A=B.rows(sp,st);X=A[int(lo):int(hi)];SS=list(B.SS);R=[];rid=[]
    if os.path.exists(out): y=np.load(out);assert (y['s']==s).all() and (y['k']==k).all() and y['win'].tolist()==SS and y['rids'].tolist()==[x['rid'] for x in X[:len(y['rids'])]];R=list(y['kl']);rid=y['rids'].tolist()
    m=B.install();C.const=Q.Const();P.ours()
    for x in X[len(R):]:
        t0=time.time();r=np.full((len(SS),n),np.nan);torch.cuda.reset_peak_memory_stats()
        for i,w in enumerate(SS):      # one window at a time: the batch is plans
            B.SS[:]=[w]
            with torch.no_grad():
                if not P.base(m,[x]): continue
                th=P.teacher(m)
                for a in range(0,n,ch): P.setrows([(s[j],k[j]) for j in range(a,min(n,a+ch))]);r[i,a:a+ch]=P.measure(m,th)
        B.SS[:]=SS;R.append(r);rid.append(x['rid']);np.savez(out+'.tmp.npz',kl=np.array(R),rids=rid,groups=[q.get('group') or q['rid'] for q in X[:len(R)]],s=s,k=k,names=z['names'],win=SS);os.replace(out+'.tmp.npz',out)
        print(x['rid'],f'{time.time()-t0:.0f} s peak {torch.cuda.max_memory_allocated()/2**30:.0f} GB',r[:,:6].round(3).tolist(),flush=True)
    print('ok')
main()
