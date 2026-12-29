"""grade268.py (python3 -I, CPU; `test` = planted errors): step 268, interleaved counters, graded by rule against the arm's OWN earlier lines
 recall slip  the left number is not the arm's own last result of that counter (start value if never written); lag = lines since that counter was last written
   stale  = an OLDER value of the same counter (the start value included)      other = the present value of another counter      else = none of these
 op slip      counter, sign or amount not as in the program           sum slip  result is not left number +- amount            missing  no readable line for the step
 right        the whole line equals the true line (one slip is carried on by every later line of that counter, so right falls faster than slips)
FROZEN (mk268.py): GATE A ends by itself >= 95 % and recall slips <= 5 a 100 lines. Pairs by text, bootstrap 95 %. Distance: slope of (extra recall slips a 100 lines) over log2 lag, texts resampled"""
import os,sys,json,re
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import numpy as np
D='/SSD/actquant_rloop/' if os.path.isdir('/SSD/actquant_rloop/E-0194') else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
ARM=dict(A='ref268_A',B='q179t68B',C='q179t68C',F='q179t68F',Z='q179t68Xz',D='q179t68Xd',E='q179t68Xe',Y='q179t68Xy')
ARM.update({a+c:f'q179t69{"Xs" if a=="S" else a}{c}' for a in 'XSN' for c in 'ET'})
WHAT=dict(A='nothing lowered but W4',B='state 8, KV 4',C='state 8, KV 2',F='8 / 4 with the forgetting recipe',Z="8 / 4, X's write rule",D='state 2, KV 4',E='state 2, KV 2',Y="8 / 2, X's write rule")
WHAT.update({a+c:w+(', equal reach' if c=='E' else ', cap .55') for a,w in zip('XSN',('OUR METHOD','ours, heads shuffled','PM-KVQ, 8-bit state')) for c in 'ET'})
LN=re.compile(r'^\s*(\d+)\.\s*([A-Z]):\s*(-?\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\s*$')
def one(s,P,text):
    n=len(P);v=dict(s);old={c:[s[c]] for c in s};last={};W={};R=np.zeros((n,6),int)  # recall kind 0 ok 1 stale 2 other 3 else, op, sum, missing, right, lag
    for l in text.split('\n'):
        m=LN.match(l)
        if m and 1<=int(m[1])<=n: W.setdefault(int(m[1])-1,m)
    t=dict(s)
    for i,(c,g,k) in enumerate(P):
        true=t[c]+(k if g=='+' else -k);a0=t[c];t[c]=true;m=W.get(i)
        if not m: R[i,3]=1;continue
        q,a,h,j,b=m[2],int(m[3]),m[4],int(m[5]),int(m[6]);R[i,1]=(q,h,j)!=(c,g,k);R[i,2]=b!=(a+j if h=='+' else a-j);R[i,4]=(q,a,h,j,b)==(c,a0,g,k,true);R[i,5]=i-last.get(q,-1)
        if q in v:
            if a!=v[q]: R[i,0]=1 if a in old[q] else 2 if a in [v[z] for z in v if z!=q] else 3
            v[q]=b;old[q].append(b);last[q]=i
    return R
def main():
    import mk268 as M;I=[M.gen(i) for i in range(M.NI)];n=M.N
    if 'test' in sys.argv:
        s,P=I[0];g=M.gold(s,P).split('\n');R=one(s,P,'\n'.join(g));assert R[:,4].all() and not R[:,:4].any();u=[i for i,p in enumerate(P) if p[0]==P[200][0] and i<200]
        def put(i,f): h=list(g);m=LN.match(h[i]);h[i]=f(m);return one(s,P,'\n'.join(h))
        L=lambda c,a,o,k,i:f'{i+1}. {c}: {a} {o} {k} = {a+k if o=="+" else a-k}'
        a=int(LN.match(g[u[-1]])[3]);r=put(200,lambda m:L(m[2],a,m[4],int(m[5]),200));assert r[200,0]==1 and r[200,5]==200-u[-1] and r[:200,:4].sum()==0 and (r[201:,0]>0).sum()==1,'stale, then the next true line is a slip against its own value'
        r=put(200,lambda m:g[200].replace(m[5]+' =',str(int(m[5])%9+1)+' ='));assert r[200,1]==1 and r[200,2]==1
        h=list(g);del h[50];r=one(s,P,'\n'.join(h));assert r[50,3]==1 and r[:,3].sum()==1;print('PLANTED ERRORS: ALL PASS');return
    import tokenizers;T=None
    for p in('models/q35_4b_w4awqclipstd_bf16/tokenizer.json',):
        if os.path.exists(D+p): T=tokenizers.Tokenizer.from_file(D+p)
    Y={}
    for a,f in ARM.items():
        f=D+f'E-0194/b/{f}.jsonl'
        if not os.path.exists(f): continue
        o={}
        for l in open(f):
            r=json.loads(l);s=r.get('stopped');s=(r.get('finish')=='stop' if s is None else s);i=int(r['group'].split('_')[1]);o[i]=(one(*I[i],r.get('text') or T.decode(r['gen'])),bool(s),len(r.get('gen') or []))
        if len(o)!=len(I): print(a,'has',len(o),': not read');continue
        Y[a]=o
    W=np.random.default_rng(0).multinomial(len(I),[1/len(I)]*len(I),4000)/len(I);st=lambda a,h:np.array([100*h(Y[a][i][0]).mean() for i in range(len(I))])
    KD=dict(recall=lambda r:r[:,0]>0,op=lambda r:r[:,1]>0,sum=lambda r:r[:,2]>0,missing=lambda r:r[:,3]>0,right=lambda r:r[:,4]>0)
    print('arm | ended by itself % | a 100 required lines: recall slips (stale, other, else) | op | sum | missing | whole line right % | texts with no slip % | tokens')
    for a in Y:
        R=np.stack([Y[a][i][0] for i in range(len(I))]);print(f"{a} {WHAT[a]:32} | {100*np.mean([Y[a][i][1] for i in range(len(I))]):.0f} | {st(a,KD['recall']).mean():.2f} ({', '.join('%.2f'%(100*(R[:,:,0]==k).mean()) for k in(1,2,3))}) | "+' | '.join('%.2f'%st(a,KD[k]).mean() for k in('op','sum','missing','right'))+f" | {100*np.mean([(r[:,:4].sum()==0) for r in R]):.0f} | {np.mean([Y[a][i][2] for i in range(len(I))]):.0f}")
    B=[(1,2),(3,4),(5,8),(9,16),(17,32),(33,64),(65,128),(129,420)];print('recall slips a 100 written lines by lag in lines (17 tokens a line)',B)
    def bl(a): R=np.stack([Y[a][i][0] for i in range(len(I))]);g=R[:,:,3]==0;return np.stack([[((R[:,:,0]>0)&g&(R[:,:,5]>=l)&(R[:,:,5]<=h)).sum(1),(g&(R[:,:,5]>=l)&(R[:,:,5]<=h)).sum(1)] for l,h in B])
    Q={a:bl(a) for a in Y};x=np.array([np.log2((l*h)**.5) for l,h in B]);x=x-x.mean()
    for a in Y: print(a,'  '.join('%.2f'%(100*q[0].sum()/max(q[1].sum(),1)) for q in Q[a]),'| lines',' '.join(str(q[1].sum()) for q in Q[a]) if a=='A' else '')
    print('pairs: recall slips a 100 lines | right % | slope of extra recall slips a doubling of lag')
    for a,b in[tuple(z) for z in('ZA','BA','DZ','YZ','EY','ED','FZ','CB')]+[('XE','NE'),('XE','SE'),('SE','NE'),('XE','C'),('XE','A'),('NE','A'),('XT','NT'),('XT','ST'),('ST','NT')]:
        if a in Y and b in Y:
            o=[]
            for k in('recall','right'): d=st(a,KD[k])-st(b,KD[k]);o.append('%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d,[2.5,97.5])))
            f=lambda w:100*((Q[a][:,0]@w)/np.maximum(Q[a][:,1]@w,1e-9)-(Q[b][:,0]@w)/np.maximum(Q[b][:,1]@w,1e-9));s=x@f(W.T)/(x@x);p=x@f(np.ones(len(I)))/(x@x);o.append('%+.2f [%.2f, %.2f]'%(p,*np.percentile(s,[2.5,97.5])));print(f'{a} - {b}:',' | '.join(o))

    late(Y,W,len(I))
def late(Y,W,n):  # FROZEN before any output of step 269: lines after PM-KVQ has ALL KV at 2 bit (cap E: new token 4,237 = line 253; cap T: 2,573 = line 154, up to its last token 5,516 = line 329); primary = whole line right
    for c,l,h in(('E',253,420),('T',154,329)):
        print(f'cap {c}, lines {l+1} to {h}: right % | recall slips a 100 | missing')
        S={a:[np.array([100*f(Y[a][i][0][l:h]).mean() for i in range(n)]) for f in(lambda r:r[:,4]>0,lambda r:r[:,0]>0,lambda r:r[:,3]>0)] for a in('X'+c,'S'+c,'N'+c,'A','Z','C') if a in Y}
        for a in S: print('  ',a,' | '.join('%.2f'%v.mean() for v in S[a]))
        for a,b in(('X','N'),('X','S'),('S','N')):
            if a+c in S and b+c in S: print('  ',a+c,'-',b+c,' | '.join('%+.2f [%.2f, %.2f]'%((u-v).mean(),*np.percentile(W@(u-v),[2.5,97.5])) for u,v in zip(S[a+c],S[b+c])))
if __name__=='__main__': main()
