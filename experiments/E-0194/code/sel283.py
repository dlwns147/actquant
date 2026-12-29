"""sel283.py (host): step 283, one (bit width, kept key rows | turned rank) a state head, from the measured output errors of step 282 (texts 16 to 23).
damage of head h in form c = P(h) x e(h, c): e = mean relative error ACROSS the normalised output, P(h) = X's price a unit of error, from X's own first-order prices at 2 and 3 bit (geometric mean of price / e over the two). Greedy along each head's lower hull, damage a byte, until the byte total is reached. u = without P(h): every head counts the same.
Plans: J* joint menu, B* bit widths only (same score, so the menu is the only difference), at X's bytes (628), 490 (= 256 more tokens) and 421 MB/100 (= 384 more)"""
import glob,numpy as np,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): import sched179 as S,price271 as PM
O=S.O;Z=[np.load(f) for f in sorted(glob.glob(O+'p282_*.npz'))];en=np.concatenate([z['en'] for z in Z]).mean(3);BS=Z[0]['ranks'].tolist();W=[2,3,4,6,8];n=len(en);print('texts',n,'bases',BS)
e=en[:,:,1].transpose(0,2,3,1,4).reshape(n,5,len(BS),768)      # text, width, basis, head
with contextlib.redirect_stdout(io.StringIO()): x,_=S.load(O+'p179h_k1');st,_=S.prices(x,np.arange(32))
BY=np.array([7488,8768,10816,14912,19008]);cost=np.stack([1344+(BY-1344)*abs(b)//128 for b in BS],1);w=np.load(O+'p278_sets.npz')['w'];XB=int(BY[[W.index(int(v)) for v in w]].sum())
def dam(t): m=e[t].mean(0);r=np.stack([st[:,i]/m[i,0] for i in(0,1)]);return np.exp(np.log(np.maximum(r,1e-12)).mean(0))*m,r
D,r=dam(slice(None));q=np.log(r[0]/r[1]);print('price / error at 2 bit over the same at 3 bit: quartiles',np.exp(np.quantile(q,[.25,.5,.75])).round(2),'| rank correlation of price and error at 2 bit %.2f'%np.corrcoef(np.argsort(np.argsort(st[:,0])),np.argsort(np.argsort(e.mean(0)[0,0])))[0,1])
print('median relative output error, rows = width, columns = basis',BS);print(np.median(e.mean(0),-1).round(4))
def flat(t): return e[t].mean(0)*1e-2,None
def pick(D,ok,T):
    c=[(i,j) for i in range(5) for j in range(len(BS)) if ok(i,j)];E=[];at=[None]*768
    for h in range(768):
        p=sorted((cost[i,j],D[i,j,h],i,j) for i,j in c);cur=max(p,key=lambda a:(a[0],-a[1]));top=min((a for a in p),key=lambda a:(a[1],a[0]));cur=top;at[h]=cur
        while True:
            lo=[a for a in p if a[0]<cur[0]]
            if not lo: break
            b=min(lo,key=lambda a:((a[1]-cur[1])/(cur[0]-a[0]),a[0]));E.append(((b[1]-cur[1])/(cur[0]-b[0]),h,cur,b));cur=b
    B=sum(a[0] for a in at);E.sort(key=lambda a:a[0])
    for s_,h,a,b in E:
        if B<=T: break
        B-=a[0]-b[0];at[h]=b
    return at,B
own=lambda i,j:BS[j]==128;allc=lambda i,j:True;keyr=lambda i,j:BS[j]<0 or BS[j]==128
def hold(at,t): d=dam(t)[0];return sum(d[a[2],a[3],h] for h,a in enumerate(at))
xw=[(0,0,W.index(int(v)),0) for v in w];half=[(slice(0,n//2),slice(n//2,n)),(slice(n//2,n),slice(0,n//2))]
plans={'W':(xw,XB)}
dam0=dam
for nm,T,k,ok,dam in(('63',XB,'B',own,dam0),('63',XB,'K',keyr,dam0),('63',XB,'J',allc,dam0),('49',4902000,'K',keyr,dam0),('49',4902000,'J',allc,dam0),('63u',XB,'B',own,flat),('63u',XB,'K',keyr,flat),('49u',4902000,'K',keyr,flat)):
    if 1:
        D=dam(slice(None))[0]
        plans[k+nm]=pick(D,ok,T);f=[hold(pick(dam(a)[0],ok,T)[0],b) for a,b in half];g=[hold(xw,b) for a,b in half];print(f'{k}{nm}: {plans[k+nm][1]/1e6:.2f} MB, forecast damage {1e3*hold(plans[k+nm][0],slice(None)):.1f} (X {1e3*hold(xw,slice(None)):.1f}) m nats; chosen on half, priced on the other: {np.mean(f)/np.mean(g):.2f} of X |',{(W[i],BS[j]):sum(a[2]==i and a[3]==j for a in plans[k+nm][0]) for i in range(5) for j in range(len(BS)) if any(a[2]==i and a[3]==j for a in plans[k+nm][0])})
nms=list(plans);np.savez(O+(sys.argv[1] if len(sys.argv)>1 else 'p283_sets.npz'),names=nms,width=np.array([[W[a[2]] for a in plans[k][0]] for k in nms]),basis=np.array([[BS[a[3]] for a in plans[k][0]] for k in nms]))
