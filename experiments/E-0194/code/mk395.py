"""mk395.py CELL .. [write] (host; CELL kr6 u60): step 395 (owed 72, p189): KV order at .60 before our KV price is retired or kept. = mk391.py, arm Ob only: Og's state cuts, KV one unit at a time in PM-KVQ's order
Cells: the counters (kr6, 100 texts, one sample) and 8K (u60, 200 items x 2 seeds). At .60 fewer KV units are down, so the order decides WHICH content is hurt, where at .50 almost all end at 2 bit
FROZEN before output: Og - Ob, items / texts resampled, 95 %: counters >= 1.9 lines or 8K >= 3 points, with the interval above 0 = our KV price earns something at .60: then 16K once. Both upper ends under their bar = with step 391 the KV order is free at both caps and our KV price is retired as an order. Else open, sizes told, no more texts
Forecast (lead): counters +0.5, 8K +1"""
import json,sys,numpy as np,mk179 as K9,mk386 as X,sched179 as S,verify179 as V
J=X.J;G5=np.array(json.load(open('wid214.json'))['G79g5']);PM=[(j,w) for w in(3,2) for l in range(8) for h in range(4) for j in(l*4+h,32+l*4+h)]
D_=X.kv.T.ravel();OWN=[]
c=np.zeros(128,bool)
while not c.all(): a=~c;a[64:]&=c[:64];j=int(np.where(a,D_,np.inf).argmin());c[j]=1;OWN.append((j%64,3-j//64))
def build(st,order,p,L,M):
    """st {token: {head: width}} replayed; KV steps of order until the bytes fit"""
    s=[8]*768;u=[4]*64;q=0;E=[]
    for n in S.grid(p,p+L):
        for h,w in st.get(n,{}).items(): assert w<s[h];s[h]=int(w);E.append((n,'s',h,int(w)))
        a=96+sum(map(K9.c,s))+K9.WIN
        while a+K9.kvb(n//128,u)>M and q<128: i,w=order[q];assert u[i]==w+1;u[i]=w;q+=1;E.append((n,'k',i,w))
        if a+K9.kvb(n//128,u)>M: return [e for e in E if e[0]<n],n-1
    return E,p+L
if __name__=='__main__':
    for c in [a for a in sys.argv[1:] if a!='write']:
        memo={};T=[];DK=[]
        for k in([''] if c[:2]=='kr' else '01'):
            D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R={'a':[],'b':[]}
            for y in D['rows']:
                m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
                if key not in memo:
                    og={n:{h:w for w,g in e.get('m',[]) for h in g} for n,e in m['tab']};f=next(n for n in S.grid(p,p+L) if n>p);z={}
                    kv0={n:[('KV'.index(r)*32+l*4+h,w) for r,l,h,w in e.get('l',[])] for n,e in m['tab']}
                    e0,r0=build(og,OWN,p,L,m['M']);t0=J(S.table(e0,'Q'));u0,u1=(V.walk(t,p,p+L,m['M'],False,False) for t in(t0,m['tab']));dk=sum(abs(u0[n][2][i]-u1[n][2][i]) for n in u1 for i in(0,1,2))/(64*len(u1));DK.append((X.norm(t0)==X.norm(m['tab']),dk));assert max(u0)==max(u1) and dk<.01,('own order + own state is not Og',p,dk)
                    for a,(st,o) in dict(a=({f:{h:int(w) for h,w in enumerate(G5) if w<8}},OWN),b=(og,PM)).items():
                        e,r=build(st,o,p,L,m['M']);t=J(S.table(e,'Q'));w=V.walk(t,p,p+L,m['M'],False,False);w0=V.walk(m['tab'],p,p+L,m['M'],False,False);z[a]=t
                        T.append((a,r-p,r0-p,next(n for n,e in t if 'l' in e)-p,next(n for n,e in m['tab'])-p,sum(w[n][2][2] for n in w)/max(1,sum(w0[n][2][2] for n in w0))))
                    memo[key]=z
                for a in 'ab': z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O'+a);z['meta'].update(tab=memo[key][a],arm='d79'+c+'O'+a,label='step395',by=dict(a='step 391: state fixed at G79g5, KV one by one in our order',b="step 395: Og's state cuts, KV one by one in PM-KVQ's order")[a]);R[a].append(z)
            for a in 'b':
                if 'write' in sys.argv: json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R[a]),open(f'{K9.SP}/q179{c}O{a}{k}.json','x'))
        print(c,'own order + own state = Og, table for table: %d of %d, largest share of unit-tokens at another width %.4f (a state cut may free more than its token needs)'%(sum(d[0] for d in DK),len(DK),max(d[1] for d in DK)))
        for a in 'ab': v=np.array([t[1:] for t in T if t[0]==a]);print(c,'O'+a,len(memo),'tables; reach %d (Og %d), first KV cut %d (Og first cut %d), 2-bit unit-tokens / Og %.2f'%tuple(v.mean(0)))
