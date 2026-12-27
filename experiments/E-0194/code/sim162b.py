"""sim162b.py (host): GPU hours of 400 rows by slots (mf), jobs and KV store, from the recorded lengths of finished arms (E-0194/b) and a step-time model fitted to L40S logs (old form reproduced within 2 % at N8; at N16 the first set is 15 % too fast, the second fits). Packed: only the attention call is faster (r2202: .47), rows above 58 a card and the packed store were never timed in this engine: an extrapolation"""
import json,heapq
E='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';L={};R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
A0,CS,CL,AT=12.5,.70,.25,.0472      # ms a step: fixed, a slot, a live row, a live row and 1,000 cached tokens (BF16 store)
def cost(MF,live,k,pk): return A0+CS*MF+(CL+.02*pk)*live+(AT-(.0472*.53 if pk else 0))*k
def run(rows,MF,pk,ref):
    """rows (generated, prediction, prompt) -> s of steps, s of prompts, steps, token-steps"""
    o=sorted(rows,key=lambda r:-r[1]) if ref else rows;MF=min(MF,len(o));w=list(o[MF:]);t=0;h=[(l-1,0,p) for l,_,p in o[:MF]];heapq.heapify(h);ms=0.;tok=0
    while h:
        e=h[0][0];n=e-t;k=sum(p+(t+e)/2-s for _,s,p in h)/1000;ms+=n*cost(MF,len(h),k,pk);tok+=n*len(h);t=e
        while h and h[0][0]==t:
            heapq.heappop(h)
            if w: l,_,p=w.pop(0);heapq.heappush(h,(t+l-1,t,p))
    return ms/1000,.4*len(o),t,tok
def split(rows,k):
    o=sorted(rows,key=lambda r:-r[1]);J=[[] for _ in range(k)]
    for i,x in enumerate(o): J[i%k if (i//k)%2==0 else k-1-i%k].append(x)
    return J
def rd(arm):
    import os;o=[]
    for k in range(20):
        n=f'{arm}_{k:02d}'
        if os.path.exists(E+n+'.jsonl'): X=json.load(open(R+'b'+n+'.json'))['rows'];o.append([(len(json.loads(l)['gen']),(x['meta']['len1']+x['meta']['len2'])/2,len(x['prompt_ids'])) for l,x in zip(open(E+n+'.jsonl'),X)])
    return o
if __name__=='__main__':
  for CS,CL,AT in((.7,.25,.0472),(.6,.1,.12)):
    print('--- ms a step = 12.5 +',CS,'a slot +',CL,'a live row +',AT,'a live row and 1K cached tokens (BF16)')
    for nm,arms,MF0 in(('N8, 400 rows (JK)',('d44bJK',),50),('N16, 400 rows (JK + JA)',('d51cJK','d56cJA'),25)):
        P=sum((rd(a) for a in arms),[]);A=[r for p in P for r in p];q=[run(p,len(p),0,0) for p in P];old=sum(x[0]+x[1]+210 for x in q);print(f'{nm}: {len(A)} rows, mean {sum(a[0] for a in A)/len(A):.0f} tokens; old form {len(P)} jobs of {MF0}: {old/3600:.2f} GPU h, {sum(x[2] for x in q)} steps, mean {sum(x[2] for x in q)/sum(x[0] for x in q):.1f} steps/s')
        for pk in(0,1):
            for k in(1,2,4,8):
                o=[]
                for MF in(25,50,75,100,150,200):
                    if not pk and MF>MF0 or MF*k>len(A): continue
                    q=[run(j,MF,pk,1) for j in split(A,k)];g=sum(x[0]+x[1]+210 for x in q);o.append(f'mf {MF}: {g/3600:.2f} h {old/g:.2f}x, last job {max(x[0]+x[1]+210 for x in q)/60:.0f} min, occ {sum(x[3] for x in q)/sum(x[2] for x in q)/MF:.2f}')
                print('  ','packed' if pk else 'BF16  ',k,'jobs |',' | '.join(o))
