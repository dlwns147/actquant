"""kl143.py (step 143): forced replay of texts the ORIGINAL wrote (FP16 weights, exact state, exact KV): KL(original || plan) beside KL(W4 exact state || plan). Engine, arenas and checks = joint138.py (imported, not edited; E-0191 cmp191.py on br185.py): every row
is an arm-P row that is never lowered (all 8 layers end at 16 bit), so ALL KV is the exact BF16 value, prompt attention unquantized; the exact 256-token window as always. One text = the rows spec['arms'] of ONE batch:
  E, E2, E3  exact FP32 state from the first prompt token (E = the in-batch reference, E2 / E3 the same again: what the slot of the batch alone changes)
  P          the plan's deployed codec from the first prompt token: compensation, RSR, FP8 queue
  L          exact state + the mean law spec['lin'] of a plan's write, no noise (E-0191 lin191.py, its step and its law function, applied to the L rows only), from the first generated token, as in step 96
spec['weights']: w4 = lib97.load(), as in every run | orig = lib97.load(fp=True), the same engine with the original's BF16 linears | w4dense = the W4 values loaded the way the original's are (plain BF16 linears, no W4Linear): the parity check of the two weight paths
spec['save'] = 1: OUT.ref143.npz, for row E at every position the K = 256 largest log-probabilities, their ids, and the log of all the rest.   spec['ref'] = {name: file of such a run}: read here.
MEASURED at every position p = the token just read (NaN before the prompt's end), nat, T = 1, summed in float64:
  kl_NAME [text, arm, p]  KL(ref || arm) over 256 tokens + one class 'all others': a lower bound of the full KL
  kl_e    KL(E of the batch || arm), full vocabulary;   kl_ek the same over E's own 256 + rest: kl_ek / kl_e = what the 256 + rest form keeps
  ent entropy, lp log-probability of the text's next token, top the most likely token
OUT.kl143.npz is written before the engine's own checks; '[k143] ALL CHECKS PASS' comes last.   usage: kl143.py --spec S --out O | kl143.py cpu143 (own arithmetic on toy logits, needs torch only)"""
import os,sys,json,numpy as np
import torch
KK=256
def tops(l,k=KK):
    """l [n, vocab] log-probabilities -> ids [n, k], lp [n, k], rest [n] (log of the summed rest, from the terms themselves, not from 1 - sum)"""
    v,i=l.topk(k,-1);return i,v,rest(l,i)
def rest(l,i): return torch.logsumexp(l.scatter(-1,i,float('-inf')).double(),-1).float()
def klk(ref,l):
    """KL(ref || l) over the reference's ids + rest; ref = (ids, lp, rest)"""
    i,v,r=ref;v,r=v.double(),r.double();return (v.exp()*(v-l.gather(-1,i).double())).sum(-1)+r.exp()*(r-rest(l,i).double())
def full(a,l): a=a.double();return (a.exp()*(a-l.double())).sum(-1)
def cpu():
    g=torch.Generator().manual_seed(0);n,V=6,5000;x=torch.randn(n,V,generator=g)*3;a=torch.log_softmax(x,-1);b=torch.log_softmax(x+.1*torch.randn(n,V,generator=g),-1);R=tops(a);f=full(a,b);k=klk(R,b);z=klk(R,a)
    p,q=a.double().exp(),b.double().exp();e=[]
    for r in range(n):
        s=set(R[0][r].tolist());o=[j for j in range(V) if j not in s];e.append(sum(float(p[r,j]*(p[r,j]/q[r,j]).log()) for j in s)+float(p[r,o].sum()*(p[r,o].sum()/q[r,o].sum()).log()))
    assert z.abs().max()==0 and (k<=f+1e-9).all() and (k>0).all() and max(abs(float(u)-v) for u,v in zip(k,e))<1e-6;print('[cpu] reference against itself exactly 0; 256 + rest = the sum written out; share of the full KL kept',(k/f).numpy().round(4).tolist(),'(toy logits are flatter than a model\'s)')
    assert float((R[1].double().exp().sum(-1)+R[2].double().exp()-1).abs().max())<1e-5;print('[cpu] ALL PASS')
if sys.argv[1:]==['cpu143']: cpu();sys.exit()
import joint138 as V
R,BN,BR,EI,C=V.R,V.BN,V.BR,V.EI,V.C;S=V.SPEC;AR=S['arms'];M=len(AR);LIN=S.get('lin');W=S['weights'];lib97=BR.lib97
class T: n=0;o={};ref={};save=None;stat={}
def weights():
    """replaces lib97.load for the two dense forms; says from the values themselves which weights are in the model"""
    L0=lib97.load
    def load(*a,**k):
        import gc,engine93hq as Q
        if W=='w4': m=L0();print('[k143] weights W4, packed; packed against fake values',m[3],flush=True);assert m[3]['values_differ']==0;return m
        if W=='orig': model,tok,rt,_=L0(fp=True)
        else:
            model,tok=lib97.R.load_model(os.environ['M4B']);tok.padding_side='left';ws=lib97.R.set_weights(model,'awqgptq4');[q.requires_grad_(False) for q in model.parameters()];rt=lib97.R.ArmRuntime(model,'a0',None);T.ws=ws
        sw=Q.W4Swap(model,os.environ['W4Q'],keep_fake=True);c=sw.check();n=sum(isinstance(x,Q.W4Linear) for x in model.modules());print(f'[k143] weights {W}: plain BF16 linears; against the packed W4 values {c}; W4 modules in the model {n}',flush=True)
        assert n==0 and c['n']>100 and (c['linears_differ']==c['n'] and c['values_differ']>1e8 if W=='orig' else c['values_differ']==0),c;del sw;gc.collect();torch.cuda.empty_cache();return model,tok,rt,None
    lib97.load=load
def install(rows):
    V.install(rows);N=len(rows);b1=EI.build;pl=[len(x['prompt_ids']) for x in rows];end=max(p+x['n_end']-1 for p,x in zip(pl,rows));T.end=end
    if LIN:      # lin191's own step around the engine's; its law only on L rows
        import lin191 as L;assert L.PLAN==LIN;L.s0=R.ls126.step_ls;R.ls126.step_ls=L.step_lin;law0=L.law;T.L=L
        def law(Sb,Sn,P,V_,k,g,be,v,a,b,c,on): return law0(Sb,Sn,P,V_,k,g,be,v,a,b,c,on*T.on)
        L.law=law
    def build(*a,**k):
        eng,ctx=b1(*a,**k);dev=eng.dev;st=eng.step;f=lambda *s,t=torch.float32,v=float('nan'):torch.full((N,end)+s,v,device=dev,dtype=t)
        T.o={n:f() for n in ['kl_e','kl_ek','ent','lp']+['kl_'+r for r in S.get('ref',{})]};T.top=f(t=torch.int32,v=-1);T.on=torch.tensor([x['meta']['arm']=='L' for x in rows],device=dev).float().repeat_interleave(32);T.re=torch.arange(N,device=dev)//M*M
        T.nx=torch.full((N,end),0,device=dev,dtype=torch.long)
        for r,x in enumerate(rows): assert len(x['hist'])==x['n_end']==end-pl[r]+1;T.nx[r,pl[r]-1:]=torch.tensor(x['hist'],device=dev)      # position p -> token p + 1
        for n,fn in S.get('ref',{}).items():
            z=np.load(fn);j=[z['groups'].tolist().index(x['group']) for x in rows[::M]];assert z['plen'][j].tolist()==pl[::M] and z['ids'].shape[1]==end and z['ids'].shape[2]==KK and all(z['sha'][q]==sha(x) for q,x in zip(j,rows[::M])),('reference of other texts',n,fn);T.ref[n]=[torch.tensor(z[q][j],device=dev) for q in('ids','lps','rest')];print(f'[k143] reference {n}: {fn}, weights {z["weights"]}',flush=True)
        if S.get('save'): n=N//M;T.save=[torch.zeros(n,end,KK,dtype=torch.int32,device=dev),torch.zeros(n,end,KK,device=dev),torch.zeros(n,end,device=dev)]
        def step(sl,toks,m=None):
            if LIN and not T.L.ORD: T.L.ORD.update({j:i for i,j in enumerate(sl.state['S'])});assert len(T.L.ORD)==24
            live=[r for r in range(N) if sl.items[r] is not None];p=[int(sl.lens[r]) for r in live];lg=st(sl,toks,m);measure(lg.reshape(N,-1),live,p);return lg
        eng.step=step;return eng,ctx
    EI.build=build
def sha(x): import hashlib;return hashlib.sha256(np.array(x['prompt_ids']+x['hist'],np.int64).tobytes()).hexdigest()[:16]
def measure(lg,live,p):
    dev=lg.device;l=torch.log_softmax(lg.float(),-1);i,q=torch.tensor(live,device=dev),torch.tensor(p,device=dev);assert all(set(range(r//M*M,r//M*M+M))<=set(live) for r in live[::M]) and all(a==p[k//M*M] for k,a in enumerate(p)),'rows of a text not in step'
    N=len(live);o=T.o;re=T.re[i];tx=i//M
    for b in range(0,N,16):
        s=slice(b,b+16);x=l[i[s]];y=l[re[s]];w=(i[s],q[s]);k=tops(y);o['kl_e'][w]=full(y,x).float();o['kl_ek'][w]=klk(k,x).float();o['ent'][w]=-(x.exp()*x).sum(-1);o['lp'][w]=x.gather(-1,T.nx[w][:,None])[:,0];T.top[w]=x.argmax(-1).int()
        for n,(I,P,Z) in T.ref.items(): c=(tx[s],q[s]);o['kl_'+n][w]=klk((I[c].long(),P[c],Z[c]),x).float()
        if T.save:
            e=i[s]%M==0;c=(tx[s][e],q[s][e])
            for d,v in zip(T.save,k): d[c]=v[e].to(d.dtype)
    T.n+=1
def finish(out,rows):
    n=len(rows)//M;f=lambda x:x.cpu().numpy().reshape(n,M,*x.shape[1:]);O={k:f(v) for k,v in T.o.items()};pl=[len(x['prompt_ids']) for x in rows[::M]];g=[x['group'] for x in rows[::M]];bad=[]
    np.savez_compressed(out+'.kl143.npz',**O,top=f(T.top),arms=AR,plen=pl,groups=g,sha=[sha(x) for x in rows[::M]],weights=W,plan=S['plan'],cmp=S['cmp'],lin=str(LIN),refs=list(S.get('ref',{})),K=KK)
    if T.save: a=[x.cpu().numpy() for x in T.save];np.savez(out+'.part.npz',ids=a[0],lps=a[1],rest=a[2],plen=pl,groups=g,sha=[sha(x) for x in rows[::M]],weights=W,end=T.end);os.replace(out+'.part.npz',out+'.ref143.npz')
    for k,x in O.items():
        for t in range(n):
            if not(np.isnan(x[t,:,:pl[t]]).all() and np.isfinite(x[t,:,pl[t]:]).all()): bad.append(('positions',k,t))
    m=lambda x:1000*np.nanmean(x);print('[k143] texts',n,'positions to',T.end,'steps',T.n,'arms',AR,'| KL x 1,000:',{k:dict(zip(AR,[round(float(m(x[:,a])),4) for a in range(M)])) for k,x in O.items() if k[:3]=='kl_'},flush=True)
    if np.nanmax(np.abs(O['kl_e'][:,0]))!=0: bad.append('E is not its own reference')
    for a,A in enumerate(AR):
        if A in 'PL' and not np.nanmean(O['kl_e'][:,a])>1e-4: bad.append((A,'changed nothing'))
        if A in('E2','E3'): print(f'[k143] {A} against E (another slot, same run): KL x 1,000 mean {m(O["kl_e"][:,a]):.2e}, largest {1000*np.nanmax(O["kl_e"][:,a]):.2e}',flush=True)
        if A in 'PL': print(f'[k143] {A}: 256 + rest keeps {np.nanmean(O["kl_ek"][:,a])/np.nanmean(O["kl_e"][:,a]):.4f} of the full KL to E',flush=True)
    r=[(t,x['meta']['rec']) for t,x in enumerate(rows[::M]) if x['meta'].get('rec')]
    if r:      # entropies the original's own run of 12-11 wrote down (E-0097, another engine, 3 decimals): position p predicts generated token p + 1 - prompt
        d=np.concatenate([O['ent'][t,0,pl[t]:]-np.array(e[1:T.end-pl[t]+1]) for t,e in r]);d=d[np.isfinite(d)];print(f'[k143] entropy of E against the record of the run that wrote the texts: mean |difference| {np.abs(d).mean():.4f}, median {np.median(np.abs(d)):.4f}, mean {d.mean():+.4f}, {len(d)} tokens',flush=True)
    if LIN and len(T.L.ST)!=24: bad.append(('law in layers',len(T.L.ST)))
    V.finish(out);print('[k143] '+('ALL CHECKS PASS' if not bad else f'FAIL (output written) {bad[:6]}'),flush=True);assert not bad
def main():
    out=sys.argv[sys.argv.index('--out')+1];rows=S['rows'];assert len(rows)==BN.EI.MF and [x['meta']['arm'] for x in rows]==AR*(len(rows)//M) and AR[0]=='E' and C.NAME==S['cmp'] and set(AR)<={'E','E2','E3','P','L'} and ('L' in AR)==bool(LIN) and not('P' in AR and W!='w4'),(C.NAME,BN.EI.MF,AR)
    for r,x in enumerate(rows): assert x['meta']['j']=='PMK' and x['meta']['pmk']['fin']==[16]*8 and bool(x['meta'].get('x'))==(x['meta']['arm']!='P') and all(x[q]==rows[r//M*M][q] for q in('prompt_ids','hist','n_end','group'))
    if '--stat-from' not in sys.argv: sys.argv+=['--stat-from','0']
    weights();BN.install=lambda:install(rows)
    if all(x['meta'].get('x') for x in rows): BN.install();BR.main()      # as joint138.main: br190.main sums up its rsr rows, there are none
    else: BN.main()
    finish(out,rows)
if __name__=='__main__': main()
