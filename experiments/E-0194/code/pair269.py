"""pair269.py (python3): p129's stricter reading of steps 268, 269, frozen before any output of the X and Xs arms: NEW recall errors on matched accesses
 matched access   a step whose counter was WRITTEN BEFORE by the arm (own output, not the prompt's start value), where in BOTH arms every earlier update of that counter is the true line and the present counter, sign and amount are read rightly: both arms need the same value at the same distance and neither has erred on it before. Missing lines and carried errors do not count; a text that stops early only loses its later accesses in both arms
 by lag (lines): near <= 8, middle 9 to 32, far > 32; by time: before / after line 253 (cap E) or 154 (cap T) = PM-KVQ has all KV at 2 bit
FROZEN: X KEEPS OLD CONTENT BETTER than N if errors a 100 matched accesses, X - N, all lags AFTER the 2-bit moment, upper end < 0 (texts resampled); far lags beside; OUR RANKING the same with X - S. `test`: an arm against itself gives 0"""
import sys,os,json,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import grade269 as G,mk268 as M,tokenizers
D=G.D;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[M.gen(i) for i in range(M.NI)];n=M.N;W=np.random.default_rng(0).multinomial(M.NI,[1/M.NI]*M.NI,4000);Y={}
for a,f in G.ARM.items():
    f=D+f'E-0194/b/{f}.jsonl'
    if os.path.exists(f):
        o={}
        for l in open(f): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=G.one(*I[i],T.decode(r['gen']))
        if len(o)==M.NI: Y[a]=np.stack([o[i] for i in range(M.NI)])
lag=np.full((M.NI,n),-1);clean={a:np.zeros((M.NI,n),bool) for a in Y}
for i,(s,P) in enumerate(I):
    last={};ok={a:{} for a in Y}
    for k,(c,_,_) in enumerate(P):
        if c in last: lag[i,k]=k-last[c]
        last[c]=k
        for a in Y: r=Y[a][i,k];clean[a][i,k]=ok[a].get(c,True) and r[3]==0 and r[1]==0;ok[a][c]=ok[a].get(c,True) and r[4]==1
def pair(a,b,lo,hi):
    m=clean[a]&clean[b]&(lag>0);t=np.zeros((M.NI,n),bool);t[:,lo:hi]=1;o=[]
    for nm,l,h in(('all',1,420),('near',1,8),('middle',9,32),('far',33,420)):
        q=m&t&(lag>=l)&(lag<=h);e=[(q&(Y[z][:,:,0]>0)).sum(1) for z in(a,b)];c=q.sum(1);f=lambda w:100*(w@(e[0]-e[1]))/np.maximum(w@c,1);b_=f(W);o.append(f'{nm} {e[0].sum()} : {e[1].sum()} of {c.sum()}, {f(np.ones(M.NI)):+.2f} [{np.percentile(b_,2.5):.2f}, {np.percentile(b_,97.5):.2f}]')
    return ' | '.join(o)
if 'test' in sys.argv: print(pair('Z','Z',0,n));sys.exit()
print('errors a : b of matched accesses, a - b a 100')
for a,b in(('Z','A'),('B','A'),('C','B'),('Y','Z'),('F','Z'),('D','Z'),('NE','B'),('XE','Z'),('XE','NE'),('XE','SE'),('SE','NE'),('XT','NT'),('XT','ST')):
    if a in Y and b in Y:
        cut=154 if 'T' in a[1:] else 253;print(f'{a} - {b} whole  :',pair(a,b,0,n))
        if len(a)>1: print(f'{a} - {b} before :',pair(a,b,0,cut));print(f'{a} - {b} AFTER  :',pair(a,b,cut,n))
