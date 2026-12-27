"""tap157.py (step 157a): what joint157.py records around any driver of the joint144 family. It wraps the driver's own install / finish from outside; no text of the driver is touched, nothing runs inside the captured graph.
OUT.r157.npz, [row, position] with position p = cached tokens before the step = place of the token just read; the entry belongs to the text's token p + 1. The first entry of a row is p = prompt - 1 (logits of the prefill); NaN / -1 elsewhere
  kl   KL(R || row) in nats, full vocabulary, float64 sums stored as float32; R = the row of the same text in the SAME batch with meta.arm 'R'. NaN where a run has no R (reference drivers)
  lp   log p of the text's next token   top1 / lp1  the row's first choice and its log p
  pr   R's probability of the text's token   loss  pr - the row's probability of it (read at pr >= .9: the sure tokens)   te  log-odds of </think>, log p - log(1 - p)   tepos  position of the first </think> in the written text, -1 none
  arms, group, plen, rids; crc [row, KV blocks, 2] (only with J157_CRC=1): crc32 of what the row stores after the step that completed that block: active state store (codes, scales, queue, all layers), KV blocks in the second arena"""
import os,zlib,numpy as np,torch
CRC=os.environ.get('J157_CRC')=='1'
TE=248069
class T: kl=lp=lp1=top=te=loss=pr=ids=None;rows=[];grp=[];pre={};crc=None;seen=0;g=None;done=False
def crc(x,c=0): return zlib.crc32(x.detach().contiguous().view(torch.uint8).cpu().numpy(),c)
def install(g,rows):
    T.g=g;T.rows=rows;T.grp=[];a={}
    for r,x in enumerate(rows): a.setdefault(x['group'],[]).append(r)
    for k,R in a.items():
        x=rows[R[0]];assert all(rows[r]['prompt_ids']==x['prompt_ids'] and rows[r]['hist']==x['hist'] and rows[r]['n_end']==len(x['hist'])==rows[r]['t_b'] and rows[r]['after']=='forced' for r in R),('rows of one text differ',k);ref=[r for r in R if rows[r]['meta']['arm']=='R'];assert len(ref)<=1;T.grp.append((R,ref[0] if ref else None))
    EI=g['EI'];b0=EI.build
    def build(*b,**k):
        eng,ctx=b0(*b,**k);dev=eng.dev;N=len(rows);end=max(len(x['prompt_ids'])+x['n_end'] for x in rows);f=lambda v,t:torch.full((N,end),v,dtype=t,device=dev)
        T.kl,T.lp,T.lp1,T.te,T.loss,T.pr=(f(float('nan'),torch.float32) for _ in range(6));T.top=f(-1,torch.int32);T.ids=torch.zeros(N,end,dtype=torch.long,device=dev);T.crc=np.zeros((N,end//128+1,2),np.uint32);T.txt=[]
        for r,x in enumerate(rows): v=x['prompt_ids']+x['hist'];T.txt.append(v);T.ids[r,:len(v)]=torch.tensor(v,device=dev)
        pf,st=eng.prefill,eng.step;c=[0]
        def prefill(ids,*b,**k):
            r=c[0];c[0]+=1;o=pf(ids,*b,**k);T.pre[r]=o[1].float().reshape(-1).to(dev)
            for R,ref in T.grp:
                if r==R[-1]: rec(R,ref,torch.stack([T.pre.pop(q) for q in R]),len(ids)-1)
            return o
        def step(sl,toks,m=None):
            L=[(R,ref,int(sl.lens[R[0]])) for R,ref in T.grp if sl.items[R[0]] is not None]
            for R,ref,p in L:
                assert all(sl.items[r] is not None and int(sl.lens[r])==p for r in R),('rows of a text apart',p)
                assert toks is None or all(int(toks[r])==T.txt[r][p] for r in R),('the text is not the forced one',p)
            lg=st(sl,toks,m);y=lg.reshape(len(rows),-1)
            for R,ref,p in L: rec(R,ref,y[R[0]:R[-1]+1] if R[-1]-R[0]+1==len(R) else y[R],p)
            if CRC: stored(sl,[r for R,_,_ in L for r in R])
            T.seen+=1;return lg
        eng.prefill,eng.step=prefill,step;return eng,ctx
    EI.build=build
def rec(R,ref,y,p):
    l=torch.log_softmax(y.double(),-1);q=torch.tensor(R,device=l.device)
    if ref is not None: k=l[R.index(ref)][None];T.kl[q,p]=(k.exp()*(k-l)).sum(-1).float()
    x=l.gather(1,T.ids[q,p+1][:,None])[:,0];T.lp[q,p]=x.float();e=min(TE,l.shape[1]-1);o=l.clone();o[:,e]=float('-inf');T.te[q,p]=(l[:,e]-o.logsumexp(-1)).float()      # the last word of the CPU stub stands for </think>
    if ref is not None: z=x[R.index(ref)].exp();T.pr[q,p]=z.float();T.loss[q,p]=(z-x.exp()).float()
    a,i=l.max(-1);T.lp1[q,p]=a.float();T.top[q,p]=i.int()
def stored(sl,live):
    J=T.g['J'];W=T.g['R'].SWM.W
    for r in live:
        n=int(sl.lens[r]);b=(n-128)//128
        if n%128 or b<1: continue
        c=0
        for j in sorted(sl.state['S']):
            d=sl.state['S'][j]
            if int(d['mode'][r])<2: d=W.d[j];assert int(d['mode'][r])>=2,('no store of this row is active',r,j)
            for k in('codes','aux','qp','qps','qv','qvs'): c=crc(d[k][r],c)
        L=J.led[r];assert L.all and len(L.b)==b,(r,n,len(L.b));k=0
        for i in sorted(J.ov):
            for role in 'KV': k=crc(T.g['oget'](i,r,role,0,b),k)
        T.crc[r,b]=(c,k)
def save(out):
    N=len(T.rows);v={k:getattr(T,k).cpu().numpy() for k in('kl','lp','lp1','top','te','loss','pr')};bad=[]
    for r,x in enumerate(T.rows):
        s=slice(len(x['prompt_ids'])-1,len(x['prompt_ids'])+x['n_end']-1);o=np.ones(v['lp'].shape[1],bool);o[s]=False
        if not(np.isfinite(v['lp'][r,s]).all() and np.isfinite(v['te'][r,s]).all() and np.isnan(v['lp'][r,o]).all() and (v['top'][r,s]>=0).all()): bad.append(('positions',r))
    for R,ref in T.grp:
        s=slice(len(T.rows[R[0]]['prompt_ids'])-1,len(T.rows[R[0]]['prompt_ids'])+T.rows[R[0]]['n_end']-1)
        if ref is not None and not(np.isfinite(v['kl'][R,s]).all() and v['kl'][R,s].min()>-1e-6 and (v['kl'][ref,s]==0).all()): bad.append(('KL',T.rows[R[0]]['group']))
    np.savez_compressed(out+'.r157.npz',arms=[x['meta']['arm'] for x in T.rows],group=[x['group'] for x in T.rows],rids=[x['rid'] for x in T.rows],plen=[len(x['prompt_ids']) for x in T.rows],n_end=[x['n_end'] for x in T.rows],crc=T.crc if CRC else np.zeros(0),tepos=[next((len(x['prompt_ids'])+i for i,t in enumerate(x['hist']) if t==TE),-1) for x in T.rows],te=v['te'],loss=v['loss'],pr=v['pr'],kl=v['kl'],lp=v['lp'],lp1=v['lp1'],top1=v['top'])
    print(f'[r157] {len(T.grp)} texts, {N} rows, {T.seen} steps; mean KL x 1,000 by arm',{a:round(1000*float(np.nanmean(v['kl'][[r for r in range(N) if T.rows[r]['meta']['arm']==a]])),3) for a in dict.fromkeys(x['meta']['arm'] for x in T.rows)} if any(z is not None for _,z in T.grp) else '-','; '+('records complete' if not bad else f'FAIL {bad[:6]}'),flush=True);assert not bad;T.done=True
def wrap(g):
    """around the driver's install and finish, which its main() looks up when it runs"""
    i0,f0=g['install'],g['finish']
    def inst(rows): i0(rows);install(g,rows)
    def fin(out): save(out);return f0(out)
    g['install'],g['finish']=inst,fin
