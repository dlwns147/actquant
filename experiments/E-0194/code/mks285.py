"""mks285.py [dry] (host; step 285; mk285.py is the replay specs' maker): the smoke specs s285 (driver joint285, tables with "w") and s285v (the same rows on the present path, driver joint207, tables with "v", the cuts of rows left out), from the group with the shortest prompt of q179c50V_s8.json: its text given, 1,100 new tokens, 8 rows in 8 slots. A spec on file is never written over
 rows 0 to 2   reference; arm X of N4 .50 and of N8 .60, their steps moved to the 128-token places this short text has (a head once a place, its lowest width there): r = 128 throughout, so s285 = s285v is asked bit for bit (smoke285.py)
 rows 3 to 7   rows alone at each width, 128 > 96 > 64; all 29 places in one cut; 96 then 64 with a width change at both, one block apart, then 48; random places, bytes by "ledger"; half of the heads to 2 bit and the others at 8 bit to 48 rows at the prompt's end
 cap           meta.M = the largest bytes the row's own table needs: a ledger that is one byte off somewhere ends the row or fails the run"""
import json,os,random,sys,mk179 as K9,verify285 as V
N=1100;D=json.load(open(f'{K9.SP}/q179c50V_s8.json'));g=min({x['group'] for x in D['rows']},key=lambda q:min((len(x['prompt_ids']),q) for x in D['rows'] if x['group']==q));R={x['meta']['arm']:x for x in D['rows'] if x['group']==g};p=len(R['s243R']['prompt_ids']);PL=[n for n in range(128*(p//128+1),p+N,128)];PL=[n for n in PL if n>=256];assert N<=1500 and N<R['s243R']['n_end'] and len(PL)==9,(p,PL)
def retime(tab):
    T={}
    for i,(_,e) in enumerate(tab):
        n=PL[i*len(PL)//len(tab)];t=T.setdefault(n,({},{}))
        for w,k,hs in e.get('v',[]): assert k==8;t[0].update({h:(w,128) for h in hs})
        for a,l,h,w in e.get('l',[]): t[1][a,l,h]=w
    return T
def table(T): return [[n,dict(**({'w':[[*f,sorted(h for h,u in T[n][0].items() if u==f)] for f in sorted(set(T[n][0].values()),reverse=True)]} if T[n][0] else {}),**({'l':[[*k,w] for k,w in sorted(T[n][1].items())]} if T[n][1] else {}))] for n in sorted(T)]
H=range(768);B=(8,6,4,3,2);RW=(128,112,96,80,64,48);X=retime(R['s243XN4_50']['meta']['tab']);kv={a:v[1] for a,v in X.items() if v[1]}
def put(**k): T={a:({},dict(kv.get(a,{}))) for a in PL if a in kv};[T.setdefault(p if q=='p' else PL[int(q[1:])],({},{}))[0].update(m) for q,m in k.items()];return T
rnd=random.Random(285);cur={h:(8,128) for h in H};Z={}
for i in range(len(PL)):
    m={}
    for h in H:
        c=[(b,r) for b in B for r in RW if b<=cur[h][0] and r<=cur[h][1] and (b,r)!=cur[h]]
        if c and rnd.random()<.25: m[h]=cur[h]=c[rnd.randrange(len(c))]
    Z[f'n{i}']=m
ROW=[('R','s243R','ledger',{PL[-1]:({},{('K',0,0):3})}),('X4','s243XN4_50','ledger',X),('X8','s243XN8_60','ledger',retime(R['s243XN8_60']['meta']['tab'])),
    ('rows','s243R','page',put(n0={h:(B[h%5],128) for h in H if h%5},n2={h:(B[h%5],96) for h in H},n4={h:(B[h%5],64) for h in H})),
    ('both','s243R','page',put(n1={h:(B[h%30//6],RW[h%30%6]) for h in H if h%30})),
    ('twice','s243R','page',put(n0={h:(6,96) for h in H},n1={h:(4,64) for h in H},n6={h:(2,48) for h in H if h%2})),
    ('random','s243R','ledger',put(**Z)),('prompt','s243R','page',put(p={h:(2,48) if h%2 else (8,48) for h in H}))]
def spec(old):
    O=[]
    for i,(a,src,by,T) in enumerate(ROW):
        y=R[src]
        if old:
            c={h:8 for h in H};U={}
            for n in sorted(T): m={h:(w,128) for h,(w,_) in T[n][0].items() if w<c[h]};c.update({h:w for h,(w,_) in m.items()});U[n]=(m,T[n][1])
            T,by={n:v for n,v in U.items() if v[0] or v[1]},'ledger'
        t=table(T);M=max(b for b,*_ in V.walk(t,p,p+N,1<<40,by).values())
        M=max([M]+[b for n,(b,*_) in V.walk([[PL[-1],{'l':[['K',0,0,3]]}]],p,p+N,1<<40,by).items() if n<=p])      # the prompt must fit before a cut at its end
        if old: t=[[n,{('v' if k=='w' else k):([[w,8,hs] for w,_,hs in v] if k=='w' else v) for k,v in e.items()}] for n,e in t]
        me={k:v for k,v in y['meta'].items() if k!='by285'};me.update(tab=t,M=M,last=p+N,arm='s285'+a,by='step 285 smoke',ref=int(a=='R'),len0=N+(8-i)/1000);me.update({} if old else dict(by285=by));O.append(dict(y,rid=f'{g}_s285{a}#1',hist=y['hist'][:N],t_b=N,n_end=N,meta=me))
    d={k:v for k,v in D.items() if k not in('rows','mf','by','k0')};return dict(d,driver='joint207' if old else 'joint285',k0=[8]*768,**({} if old else dict(by='page')),mf=8,rows=O)
if __name__=='__main__':
    for nm,o in(('s285',False),('s285v',True)):
        s=spec(o);f=f'{K9.SP}/{nm}.json';print(nm,f'group {g}, prompt {p}, {N} new tokens;',[(x['meta']['arm'][4:],sum(len(q) for _,e in x['meta']['tab'] for *_,q in e.get('v' if o else 'w',[])),x['meta']['M']) for x in s['rows']])
        if 'dry' in sys.argv: continue
        if os.path.exists(f): assert json.load(open(f))==s,(f,'is on file with other content: not written');print(f,'is on file, the same')
        else: json.dump(s,open(f,'x'))
