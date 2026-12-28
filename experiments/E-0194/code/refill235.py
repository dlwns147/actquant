"""refill235.py (step 235 b) = refill234.py with a check at the first step that the slots hold whole groups = refill207.py (read at run time, not edited) + PAIRED REPLAY: rows of one question group stand in slots side by side, all given the same text; every token the full next-token law q of a cut row is held against the law p of the group's uncut row (meta.ref = 1) of the same step and batch. Use: go207.py refill179kq.py --base refill234.py ..
Per row and token the 16 numbers of COL, float32 -> OUT.sx.npz (one array a row, name = rid; row i belongs to the token i+1 of the text, as 'st').
HOW: refill162c.py's text is changed when it is compiled (a hook on compile() for that one file), so the chain 207 > 179w > 179 > 162c stays as it is
s_* = the same under the law that is really SAMPLED (temperature, top-k, top-p of the production sampler): OUT = mass of the cut model's sampled law on tokens the uncut model's sampled law does not hold"""
import os,builtins
_c234=builtins.compile
COL=('dsur','kl_qp','kl_pq','H_p','H_q','codex','p2','pq','tv','rise_sur','pmax','q_at_pmax','lp','lq','s_out','s_tv')
def pair234(sl,lsm,lg,ch,smp,live):
    import torch;S=sl.items;at={}
    if not pair234.ok:      # whole groups only: r3362 lost 14 minutes when 100 slots held 5.26 groups of 19
        g=[S[r]['x']['group'] for r in live];n=g.count(g[0]);assert all(g.count(q)==n for q in set(g)) and lsm.shape[0]%n==0,('slots do not hold whole groups',lsm.shape[0],n);pair234.ok=True
    for r in live:
        if S[r]['x']['meta'].get('ref')==1: at[S[r]['x']['group']]=r
    ref=[at[S[r]['x']['group']] for r in live];assert all(len(S[r]['_gen'])==len(S[k]['_gen']) and S[r]['x']['hist']==S[k]['x']['hist'] if len(S[r]['_gen'])<3 else len(S[r]['_gen'])==len(S[k]['_gen']) for r,k in zip(live,ref)),'pairs out of step'
    out=torch.zeros(lsm.shape[0],len(COL));lg=lg.float().reshape(lsm.shape[0],-1);ch=ch.to(lsm.device)
    for a in range(0,len(live),24):
        i=torch.tensor(live[a:a+24],device=lsm.device);j=torch.tensor(ref[a:a+24],device=lsm.device);lq,lp=lsm[i],lsm[j];q,p=lq.exp(),lp.exp();d=q-p;u=torch.unique(torch.cat([i,j]));w=torch.softmax(smp.warp(None,lg[u]),-1);sq,sp=w[torch.searchsorted(u,i)],w[torch.searchsorted(u,j)];m=p.argmax(-1,keepdim=True);c=ch[i][:,None]
        out[live[a:a+24]]=torch.stack([-(d*lp).sum(-1),(q*(lq-lp)).sum(-1),(p*(lp-lq)).sum(-1),-(p*lp).sum(-1),-(q*lq).sum(-1),(p*p*(lp-lq).clamp_min(0)**2).sum(-1),(p*p).sum(-1),(p*q).sum(-1),.5*d.abs().sum(-1),-(d.clamp_min(0)*lp).sum(-1),p.gather(1,m)[:,0],q.gather(1,m)[:,0],lp.gather(1,c)[:,0],lq.gather(1,c)[:,0],(sq*(sp<=0)).sum(-1),.5*(sq-sp).abs().sum(-1)],1).cpu()
    return out.numpy()
pair234.ok=False
def _new(src,name,*a,**k):
    if isinstance(src,str) and str(name).endswith('refill162c.py') and 'def serve(' in src:
        for x,y in(("        for r in live:\n            it=sl.items[r];n=len(it['_gen'])\n            if n>=it['x']['t_b']-stat:","        P2=pair234(sl,lsm,lg,ch,smp,live)\n        for r in live:\n            it=sl.items[r];n=len(it['_gen']);it.setdefault('sx',[]).append(P2[r].copy())\n            if n>=it['x']['t_b']-stat:"),
            ("    wall=time.time()-t0\n    with open(a.out,'w') as f:","    wall=time.time()-t0;np.savez_compressed(a.out+'.sx.npz',COL=np.array(COL),**{x['rid']:np.stack(it['sx']) for x,it in zip(rows,its)})\n    with open(a.out,'w') as f:")): assert src.count(x)==1,(src.count(x),x);src=src.replace(x,y)
        print('[r234] paired replay on',flush=True)
    return _c234(src,name,*a,**k)
compile=_new
_f234=os.path.join(os.path.dirname(os.path.abspath(__file__)),'refill207.py');exec(_c234(open(_f234).read(),_f234,'exec'),globals())
