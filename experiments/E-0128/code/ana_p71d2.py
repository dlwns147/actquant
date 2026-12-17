import json, sys, numpy as np
SP=sys.argv[1]
def loopstart(g,n=16):
    # first position from which the tail is periodic-ish: last 1500 tokens: fraction of 16-grams seen earlier in the sequence
    g=list(g)
    if len(g)<2000: return None
    seen=set(); first=None; run=0
    rep=np.zeros(len(g)-n+1,bool)
    for i in range(len(g)-n+1):
        t=tuple(g[i:i+n])
        if t in seen: rep[i]=True
        seen.add(t)
    return rep
for a in ('P69H7','P52DB7','P69HG7'):
    R=[json.loads(l) for l in open(f'{SP}/{a}.jsonl')]
    cap=[r for r in R if r['cap']]; nc=[r for r in R if not r['cap']]
    fr=[];st=[];fr_nc=[]
    for r in cap:
        rep=loopstart(r['g']); 
        tail=rep[-4000:].mean(); fr.append(tail)
        # loop onset: first index after which >80% of 16-grams in next 500 are repeats
        c=np.convolve(rep,np.ones(500)/500,'valid'); k=np.where(c>0.8)[0]; st.append(k[0] if len(k) else -1)
    for r in nc[:150]:
        rep=loopstart(r['g']); 
        if rep is not None: fr_nc.append(rep.mean())
    fr=np.array(fr); st=np.array(st)
    print(a,'capped',len(cap),'tail-4000 repeated-16gram frac mean %.2f; >0.8 in %.2f of capped; loop onset median %s (found in %d)'%(fr.mean(),(fr>0.8).mean(),np.median(st[st>=0]) if (st>=0).any() else None,(st>=0).sum()),'| noncap (n>=2000) rep frac %.2f (n=%d)'%(np.mean(fr_nc) if fr_nc else -1,len(fr_nc)))
