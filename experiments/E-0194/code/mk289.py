"""mk289.py CLASS [L | P] [d] (host): STEP 289 (review 1230-0345, D1): natural answers of arm L = X unchanged until its own menu (state 8 6 4 3 2, KV 4 3 2) admits no further KV block, then key rows of state heads (128 > 112 .. 48) by the direct price of step 287, least damage a freed byte (late.py). Specs q179<c>50WL0 | 1 = q179<c>50X0 | 1 row by row: same items, seeds, caps, slots; only the table is longer. Bytes: whole heads by X's ledger, heads with fewer rows by 256 B pages + 4 B each. Rows are masked, not packed: memory is bookkeeping here
FROZEN before output, .50, 400 rows against X on file (r3016, r3017; pooled engine: same tokens): whole right rate
 1 every row that X ends is the same text in L (else told, and the difference counted)
 2 L goes on if it rescues >= 12 of the 400 at N4 and the interval of L - X is above 0 ; then again with the cap 1.84 MiB a text lower (X's measured extra), and the owed rivals with the same action: PM-KVQ on the GGA+PW state + rows
 3 fewer than 12: kept rows end. Forecast: the .70 / .80 runs say +9 (N4) if a rescued text goes on as well as an uncut one; mine +5
ARM P (WP0, WP1; added 12-30 04:0x after step 288 passed its frozen rule, before any answer of L or P): the EARLY queue of step 288 (bits, key rows and KV in one queue by direct prices), same byte rule as L. Same three rules; P against L decides which of the two goes on (more right; interval across 0: L, it leaves X untouched)
ARM M (WM0, WM1; added 12-30 04:5x after the counters of L and P were read and BEFORE any N4 answer of any arm): L had a fault of mine: at X's end it first sent the 145 heads X still held at 3 to 6 bit to 2 bit (price 46 -> 460 m nats a token, why290.py) although rows free the same bytes for 2. M = X to its end, then ONE queue over widths and rows from X's own places. It replaces L under the same three rules
Told beside: right among rescued-and-ended, maths and puzzles apart, KL is not used"""
import json,sys,functools,numpy as np,late as T;S=T.S;Q=T.Q;MIX=np.where(np.asarray(Q.RR)==128,Q.LEDG,Q.PAGE);DN=np.stack([Q.st[:,[2,3,4,6,8].index(b)]+T.r7[Q.ROWS.index(q)] for b,q in zip(Q.WB,Q.RR)],1);ARM=next((a for a in 'PM' if a in sys.argv[2:]),'L');SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
def conv(tab): return [[n,{**({'w':[[w,128,h] for w,h in e['m']]} if 'm' in e else {}),**({'l':e['l']} if 'l' in e else {})}] for n,e in tab]
def table(E):
    D={}
    for n,k,i,w in E: D.setdefault(n,{'s':{},'k':{}})[k][int(i)]=w
    o=[]
    for n,d in sorted(D.items()):
        e={}
        if d['s']: e['w']=[[*f,sorted(i for i,u in d['s'].items() if u==f)] for f in sorted(set(d['s'].values()),reverse=True)]
        if d['k']: e['l']=[['KV'[u//32],u%32//4,u%4,int(w)] for u,w in sorted(d['k'].items())]
        o.append([n,e])
    return o
def solve2(M,p,T):
    """arm M: X's queue to X's end; then, from the places X's state heads really have there, one queue over widths AND rows (and KV if any is left): least direct price a freed byte (DN, MIX)"""
    E,e=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);E=[(n,k,i,(int(w),128) if k=='s' else int(w)) for n,k,i,w in E]
    if e>=p+T: return E,e,e
    ix={(int(a),int(c)):j for j,(a,c) in enumerate(zip(Q.WB,Q.RR))};cur=np.full(768,ix[8,128]);kd=np.zeros(128,bool);by=np.asarray(MIX,float);D=Q.kv.T.ravel();n=128*((e+1)//128);assert n==e+1
    for _,k,i,w in E:
        if k=='s': cur[i]=ix[w]
        else: kd[i+64*(3-w)]=1
    st=96+by[cur].sum();F=list(E);need=lambda q:st+S.WIN+q*(S.B4-(S.SV*kd).sum())>M
    while n<p+T:
        q=n//128
        while need(q):
            f=by[cur][:,None]-by[None];v=np.where(Q.MONO[cur]&(f>0),np.maximum(DN-DN[np.arange(768),cur][:,None],1e-30)/np.maximum(f,1),np.inf);j=int(v.argmin());a=~kd;a[64:]&=kd[:64];y=np.where(a,D/(S.SV*q),np.inf);g=int(y.argmin())
            if y[g]==np.inf and v.flat[j]==np.inf: return [z for z in F if z[0]<n],n-1,e
            if v.flat[j]<=y[g]: i,c=divmod(j,len(by));st-=by[cur[i]]-by[c];cur[i]=c;F.append((n,'s',i,(int(Q.WB[c]),int(Q.RR[c]))))
            else: kd[g]=1;F.append((n,'k',g%64,3-g//64))
        n+=128
    return F,p+T,e
@functools.lru_cache(None)
def plan(p,M,cl):
    if ARM=='L': return T.solve(M,p,S.LIM[cl])
    if ARM=='M': return solve2(M,p,S.LIM[cl])
    E,e,_=Q.solve(M,p,S.LIM[cl],by=MIX,D=DN);return E,e,S.solve('Q',M,p,S.LIM[cl],Q.st,Q.kv,np.ones((768,5),bool),0)[1]
if __name__=='__main__':
    c=sys.argv[1];cl=dict(a='N4',b='N8',c='N16')[c];g=[]
    from multiprocessing import Pool
    ks=sorted({(len(y['prompt_ids']),y['meta']['M'],cl) for s in'01' for y in json.load(open(SP+f'q179{c}50X{s}.json'))['rows']})
    with Pool(8) as po: PL=dict(zip(ks,po.starmap(plan,ks,chunksize=2)))
    print(len(ks),'plans',flush=True)
    for s in'01':
        d=json.load(open(SP+f'q179{c}50X{s}.json'));assert d.get('k0',[8])==[8]*len(d.get('k0',[8]));ch=0
        for y in d['rows']:
            m=y['meta'];p=len(y['prompt_ids']);assert m['M']==S.cap(.5,cl,p);E,e,e0=PL[p,m['M'],cl];t=table(E);x=conv(m['tab']);n0=x[-1][0]
            for a in x: a[1].get('w',[]).sort(key=lambda q:-q[0])
            A=[q for q in t if q[0]<=n0];assert ARM=='P' or len(A)==len(x) and all(u[0]==v[0] and sorted(map(str,u[1].get('w',[])))==sorted(map(str,v[1].get('w',[]))) and sorted(map(str,u[1].get('l',[])))==sorted(map(str,v[1].get('l',[]))) for u,v in zip(A,x)),('not X up to its end',y['rid'],n0,e0)
            m['tab']=t;m['arm']=m['arm'][:-1]+'W'+ARM;m['by']='step 289, arm '+ARM;m['by285']='mix';y['rid']=y['rid'].replace('X','W'+ARM);g.append((e0-p,e-p));ch+=len(t)>len(x)
        d.update(driver='joint285',by='mix');print(cl,s,len(d['rows']),'rows, longer tables',ch,'X end',np.median([a for a,_ in g]),'L end',np.median([b for _,b in g]),min(b for _,b in g),flush=True)
        if 'd' not in sys.argv: json.dump(d,open(SP+f'q179{c}50W{ARM}{s}.json','x'))
