"""mk393.py [write] (host): step 393 (p189): the control step 391 lacks. Oa and H differ in more than how KV falls: Oa runs in our driver (state 8 bit until its first table entry, no exact first KV token), and 57 of 100 counter texts part before either cuts KV. Arm Od = Oa exactly (same table entry of the state, driver, ledger) but ALL 64 KV units go down at once at arm H's own tokens (H's meta.pmk.nb), and the text ends where H's does
Cells kr1 (counters) and u50 (8K). FROZEN before output: Oa - Od >= 1.9 lines (counters; 3 points at 8K) with the 95 % interval above 0 = cutting KV one unit at a time earns it; Od - H by the same bars = the driver's start does. Neither = open, told so. Forecast (lead): Oa - Od +3, Od - H 0"""
import json,sys,numpy as np,mk179 as K9,mk386 as X,sched179 as S,verify179 as V
for c in('kr1','u50'):
    T=[];memo={}
    for k in([''] if c=='kr1' else '01'):
        D=json.load(open(f'{K9.SP}/q179{c}O{"a" if c=="kr1" else "c"}{k}.json'));nb={x['meta']['item']:x['meta']['pmk']['nb'] for x in json.load(open(f'{K9.SP}/q179{c}H{k}.json'))['rows']};R=[]
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];N=nb[m['item']];key=(p,N)
            if key not in memo:
                st={n:{h:w for w,g in e.get('m',[]) for h in g} for n,e in m['tab'] if 'm' in e};assert len(st)==1;E=[];w0=4
                for n in S.grid(p,p+L):
                    w=next((w for w in(4,3,2) if n//128*K9.PQ[w]<=N*K9.PQ[2]),0)
                    if not w: break
                    E+=[(n,'s',h,int(v)) for h,v in st.get(n,{}).items()]
                    while w0>w: w0-=1;E+=[(n,'k',u,w0) for u in range(64)]
                t=X.J(S.table(E,'Q'));a=V.walk(t,p,p+L,m['M'],False,False);b=V.walk(m['tab'],p,p+L,m['M'],False,False);h=128*N+127;memo[key]=t;T.append((max(a)-p,max(b)-p,min(h,p+L)-p,next(n for n,e in t if 'l' in e)-p,next(n for n,e in m['tab'] if 'l' in e)-p))
            z=X.J(y);o='79'+c+('Oa' if c=='kr1' else 'Oc');assert z['rid'].count(o)==1;z['rid']=z['rid'].replace(o,'79'+c+'Od');z['meta'].update(tab=memo[key],arm='d79'+c+'Od',label='step393',by="step 393: Oa's state, all KV units at once at H's tokens");R.append(z)
        if 'write' in sys.argv: json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R),open(f'{K9.SP}/q179{c}Od{k}.json','x'))
    v=np.array(T);print(c,len(T),'tables; reach Od %d, Oa %d, H %d; first KV cut Od %d, Oa %d'%tuple(v.mean(0)),'| reach Od - H',sorted(set((v[:,0]-v[:,2]).tolist()))[:6])
