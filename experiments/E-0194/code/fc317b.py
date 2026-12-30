"""fc317b.py (host, numpy) = fc317.py with the MEASURED whole-state ratios of step 317 in place of the 1/P law (same ratio for every head; 2 bit at P1, P2 extrapolated by P^-.5; the 2-bit price scaled by .67, its measured size). CPU forecast for round i17 (lead's idea): a state head's format = (bits, queue slots n) under FILL, rounding noise a token ~ 9 / (n + 1) of the price at 8 slots. Greedy lower convex hull a unit, KV in the same queue, cap r; forecast KL sum over tokens UP TO the reach of the fixed arm, against slots fixed at 8.
Assumes: the whole price is rounding noise (at 2 bit part is lost content: optimistic); 8-bit absolute noise from the step ratio to 6 bit; steps free to raise n when b falls. share = part of the 2-bit price that follows 9/(n+1)"""
import numpy as np
z=np.load('../fill_price.npz');st,kv=z['st'],z['kv'];st=np.maximum(np.maximum.accumulate((st-st[:,4:])[:,::-1],1)[:,::-1],0)
W=[2,3,4,6,8];B=dict(zip(W,(7488,8768,10816,14912,19008)));e8=st[:,3]*(63/255)**2/(1-(63/255)**2);dmg=st+e8[:,None]
UB=768*19008;KB={4:1114112,3:851968,2:589824};WIN=4194304
RT={8:{1:2.94,2:2.2,3:1.9,4:1.6,9:1,17:1},6:{1:3.94,2:2.5,3:1.97,4:1.7,9:1,17:.75},4:{1:3.42,2:2.13,3:1.75,4:1.5,9:1,17:.7},3:{1:2.91,2:2.08,3:1.7,4:1.48,9:1,17:.67},2:{1:3.2,2:2.2,3:1.8,4:1.54,9:1,17:.64}}
dmg[:,0]*=.67
def hull(o):
    o=sorted(o,key=lambda x:(-x[0],x[1]));c=[o[0]]
    while 1:
        b,d=c[-1];n=[(max(x[1]-d,0)/(b-x[0]),x[0],x[1]) for x in o if x[0]<b]
        if not n: return c
        r,b2,d2=min(n,key=lambda x:(x[0],x[1]));c.append((b2,d2))
def run(slots,T,r,share,start=None,upto=1<<40):
    p=400;full=UB+WIN+((p+T)//128)*KB[4];cap=r*full;S=[]
    for h in range(768):
        o=[(B[w]+264*(n-8),dmg[h,i]*RT[w][n+1]) for i,w in enumerate(W) for n in slots]
        top=max(o) if start is None else (B[8],dmg[h,4]);c=hull([x for x in o if x[0]<=top[0]]+[top]);S.append(c)
    s0=sum(c[0][0] for c in S);d0=sum(c[0][1] for c in S)
    sb=[(max(b[1]-a[1],0)/(a[0]-b[0]),a[0]-b[0],b[1]-a[1]) for c in S for a,b in zip(c,c[1:])];sb.sort();j=0;tot=0;s=s0;d=d0
    ku=[4]*64;reach=None
    for blk in range(p//128,(p+T)//128):
        kb=lambda:sum(KB[w] for w in ku)/64*blk
        while s+WIN+kb()>cap:
            q=[((kv[u,0] if ku[u]==4 else kv[u,1])/((262144/64)*blk),u) for u in range(64) if ku[u]>2]
            a=min(q) if q else (9e9,0);b=sb[j][0] if j<len(sb) else 9e9
            if a[0]==b==9e9: reach=blk*128-p;break
            if b<=a[0]: s-=sb[j][1];d+=sb[j][2];j+=1
            else: d+=kv[a[1],0 if ku[a[1]]==4 else 1];ku[a[1]]-=1
        if reach: break
        if blk*128-p<upto: tot+=d*128
    return tot,reach or T
for T in(5120,12288,24576):
    for r in(.5,.6):
        a,ra=run([8],T,r,1.);print(T,r,'fixed 8: nats %.2f reach %d'%(a,ra),end=' | ')
        for nm,sl in(('0,1,3,8',[0,1,3,8]),('0..16',[0,1,2,3,8,16]),('3,8',[3,8]),('0,8',[0,8])):
            b,rb=run(sl,T,r,1.,upto=ra);print(f'{nm}: x{b/a:.2f} reach {rb}',end=' | ')
        print()
