"""poc143.py (host, seconds, no GPU): proof of concept of the score + search on MEASURED curves (step 141, 32 calibration texts, KL x 1,000 to the 8-bit state with KV 3 bit).
Setting of step 141: limit 60,245,344 B, state 8 bit + queue first, prompt 217 tokens, KV 3 bit; units: KV blocks 3 -> 2 bit (count k), state groups of 256 heads 8 -> 3 bit (2,621,440 B each): NP (outside the 58), FA (fast third), SL (slow third; overlaps NP, so NP is used with nothing else and FA with SL).
Damage of a unit lowered at s, at token t: state G(t - s), measured to 2,048 tokens, then held at its last value; KV block d_K = the oldest-block arm / 10 (no build-up). Damages add (assumed).
Score of a schedule = sum over t of P(still running at t) x damage(t); P = exp(-(t - t0) / R), R = mean tokens left when memory is first full.
Search: bytes(t) <= M at every token. exact = every switch time of every group (or never), KV count then follows from the ledger; dual = prices on memory, each unit alone, then repair. They must agree"""
import numpy as np,glob,itertools,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';M=60245344;U8=14598240;WIN=8388608;B3,B2=851968,598016;GB=2621440;P0=217;END=P0+8192;BL=128
def load(g):
    F=sorted(glob.glob(D+f'j141{g}_?.jsonl.r141.npz'));Z=[np.load(f) for f in F];return np.concatenate([z['kl_u'] for z in Z]),Z[0]['arms'].tolist()
def curve(g,a):
    x,ar=load(g);c=[np.nanmean(x[:,ar.index(f'{a}{s}'),s:s+2048],0) for s in(4096,5760)];c=np.mean(c,0)*1000;return np.array([c[i:i+BL].mean() for i in range(0,2048,BL)])      # one value a block of 128 tokens
G={}
for n,g in(('NP','N'),('FA','F'),('SL','S')):
    try: G[n]=curve(g,'S')
    except (IndexError,ValueError): print(n,'not on file yet')
dK=curve('S','K').mean()/10;print('damage of one KV block 3 -> 2 bit',round(dK,3),'a token (KL x 1,000); a state group after 128, 512, 1,024, 2,048 tokens:',{k:[round(float(v[i]),1) for i in(0,3,7,15)] for k,v in G.items()},'; KV of the same bytes',round(dK*GB/(B3-B2),1))
blk=lambda n:(n-128)//128 if n>128 else 0
T=np.arange(P0+1,END+1);full=U8+WIN+np.array([blk(n) for n in T])*B3;t0=int(T[np.argmax(full>M)]);T=np.arange(t0,END+1,BL);nb=np.array([blk(n) for n in T]);full=U8+WIN+nb*B3;print('memory is first full at',t0,'cached tokens; steps',len(T))
g=lambda c,i:np.concatenate([np.zeros(i),np.concatenate([c,np.full(200,c[-4:].mean())])[:len(T)-i]])
def ev(times,w):
    """times: {group: index of T or None}"""
    f=np.zeros(len(T));d=np.zeros(len(T))
    for n,i in times.items():
        if i is not None: f[i:]+=GB;d+=g(G[n],i)
    k=np.maximum.accumulate(np.maximum(0,np.ceil((full-f-M)/(B3-B2))));bad=k>nb;return (np.inf if bad.any() else float((w*(d+k*dK)).sum()/w.sum())),k
def exact(names,w):
    o=min((ev(dict(zip(names,c)),w)[0],tuple(-1 if x is None else x for x in c)) for c in itertools.product([None,*range(len(T))],repeat=len(names)));return o[0],dict(zip(names,[None if x<0 else x for x in o[1]]))
def dual(names,w):
    """lambda(t) = shadow price of memory while KV blocks are the marginal unit: w(t) x dK / bytes of a block; each group alone: least damage - price x bytes it frees"""
    lam=w*dK/(B3-B2)*(full>M);o={}
    for n in names: c=[(float((w*g(G[n],i)).sum()-(lam[i:]*np.minimum(GB,np.maximum(0,full[i:]-M))).sum()),i) for i in range(len(T))]+[(0.,None)];o[n]=min(c,key=lambda z:z[0])[1]
    return ev(o,w)[0],o
say=lambda i:'never' if i is None else f'{T[i]}'
def last(names,w):
    """KV first: both state groups together, as late as the limit allows (the rule of step 139 (c))"""
    for i in reversed(range(len(T))):
        v=ev({n:i for n in names},w)[0]
        if np.isfinite(v): return v,i
    return ev({n:None for n in names},w)[0],None
names=('FA','SL');stat={n:np.nanmean([np.nanmean(load(g)[0][:,load(g)[1].index('S0'),s:s+2048]) for s in(4096,5760)])*1000 for n,g in(('FA','F'),('SL','S'))};print('static damage of a group at 3 bit from the first token',{k:round(float(v),1) for k,v in stat.items()})
for nm,d in(('oldest KV blocks',curve('S','K').mean()/10),('KV blocks after the first 14',curve('F','C').mean()/10)):
    dK=d;print(f'\nKV lowered: {nm}, {dK:.3f} a block, {dK*GB/(B3-B2):.1f} for the bytes of a state group\n mean tokens left | KV first, state last | state first | FA at 3 bit from the first token, then KV | OURS (switches) | OURS by dual | OURS lower than the best of the others by')
    for R in(500,1000,2000,1e9):
        w=np.exp(-(T-t0)/R);L,li=last(names,w);b=ev({n:0 for n in names},w)[0];f=full-GB;k=np.maximum.accumulate(np.maximum(0,np.ceil((f-M)/(B3-B2))));st=stat['FA']+(w*k*dK).sum()/w.sum();c,q=exact(names,w);e,_=dual(names,w);r=min(L,b,st);print(f'{"to the limit" if R>1e8 else int(R):>17} | {L:6.2f} ({say(li)}) | {b:6.2f} | {st:6.2f} | {c:6.2f} (FA {say(q["FA"])}, SL {say(q["SL"])}) | {e:6.2f} | {100*(1-c/r):.0f} %')
