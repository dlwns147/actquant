"""read42.py ARM...: exact-state arms of step 41 against the first ARM: where the texts part, who closes, when, and how the open texts look (loops, re-check words per 1,000 tokens after 4,096)"""
import sys,json,numpy as np,re
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';D=B+'E-0191/out/f/f';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');R={}
for n in sys.argv[1:]:
    R[n]={}
    for i,q in enumerate(('0a','0b','1a','1b')):
        for l in open(D+f'{n}_{q}.jsonl'):
            r=json.loads(l);g=r['gen'];R[n][(q[0],r['group'])]=np.array(g,dtype=np.int32)
k=sorted(set.intersection(*[set(x) for x in R.values()]));print('texts',len(k));A=sys.argv[1]
cl=lambda g:(np.flatnonzero(g==248069)[:1].tolist() or [99999])[0]
W=re.compile(r'\b(wait|alternatively|let me re|double[- ]check|let\'s check|re-?read|hmm|actually)\b',re.I)
for n in R:
    c=np.array([cl(R[n][x]) for x in k]);h=[];lp=0;m=0
    for x in k:
        g=R[n][x][4096:(cl(R[n][x]) if cl(R[n][x])<99999 else None)]
        if len(g)<512: continue
        m+=1;t=T.decode(g.tolist());h.append(len(W.findall(t))/len(g)*1000);z=g[-1024:];lp+=len(set(zip(*[z[i:].tolist() for i in range(8)])))<.35*len(z)
    print(n,'closed by 2k 4k 8k 16k %',[round(100*(c<b).mean(),1) for b in(2048,4096,8192,16384)],'re-check words per 1,000 tokens after 4,096: median %.2f'%np.median(h),'(%d texts), repeating tail %.1f %%'%(m,100*lp/m))
    if n!=A:
        f=np.array([(np.flatnonzero(R[n][x][:min(len(R[n][x]),len(R[A][x]))]!=R[A][x][:min(len(R[n][x]),len(R[A][x]))])[:1].tolist() or [99999])[0] for x in k]);ca=np.array([cl(R[A][x]) for x in k]);print('   against',A,': texts part at token (10, 50, 90 %)',np.percentile(f,[10,50,90]).round().tolist(),'closed only here',int(((c<99999)&(ca==99999)).sum()),'only there',int(((c==99999)&(ca<99999)).sum()),'both',int(((c<99999)&(ca<99999)).sum()))
