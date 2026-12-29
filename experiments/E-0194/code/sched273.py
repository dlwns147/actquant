"""sched273.py (host, no GPU), step 273: what a different state-against-KV exchange rate does to X's queue on the counters: KV prices times lam, same solver, same menu, same cap. Printed BEFORE any run: reach, first token with all KV at 2 bit, mean KV and state bits over the text, X's own forecast damage"""
import json,numpy as np,sched179 as S,mk268 as K,price271 as P
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32))
Z=json.load(open(K.SP+'q179t69XH.json'))['rows'][0]
p=len(Z['prompt_ids'])
def path(E,end):
    ev={};[ev.setdefault(n,[]).append((k,i,w)) for n,k,i,w in E];s=np.full(768,8);u=np.full(64,4);o=[]
    for n in range(p,end+1):
        for k,i,w in ev.get(n,[]): (s if k=='s' else u)[i]=w
        o.append((u.mean(),s.mean(),(u==2).all()))
    return np.array(o,float)
if __name__=='__main__':
    print('prompt',p)
    for c,r in(('H',.5),('K',.6)):
        M=json.load(open(K.SP+f'q179t69X{c}.json'))['rows'][0]['meta']['M'];base=None
        for lam in(1,0,.25,.5,2,4,8,1e9):
            E,end=S.solve('Q',M,p,7500,st,kv*max(lam,1e-12),P.m,0);o=path(E,end);d=S.rates(E,p,7500,st,kv).sum(0)[:7031].cumsum()
            t=[x for x in(1000,2000,3000,4000,5000,6000,7000) if p+x<=end];f=np.flatnonzero(o[:,2])
            e={(k,i,w):n for n,k,i,w in E};base=e if lam==1 else base;print(f'cap {r} lam {lam:<6g} holds {end-p} all KV 2 bit at {f[0] if len(f) else None} | KV bits',[round(o[x,0],2) for x in t],'| state bits',[round(o[x,1],2) for x in t],f'| forecast {d[min(end-p,7031)-1]:.2f}')
