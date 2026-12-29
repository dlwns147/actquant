"""wneed271.py (host): step 271, need271.npz -> weight files for WEIGHTS of price103 (one value a history token), and the CHECK of the weight on the counters, where the needed line is known
 m = max(0, log p full - log p short); w = m / mean over the priced span (tokens 4,225 to 6,272 of a text), so a text's weights sum as all-ones do
FROZEN CHECK before looking: on the counters' true answers m at the tokens of the LEFT number, for values last written beyond the short context (over 16 lines, about 270 tokens) is at least 5 times the mean over all other tokens; else the weight does not see old content and the step ends"""
import json,os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import mk268 as M,tokenizers
z=np.load(M.D+'E-0194/need271.npz');T=json.load(open(M.SP+'need271.json'));m=lambda t:np.maximum(0,z[t['rid']+'_full']-z[t['rid']+'_short']);tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');W,O={},{};q=[]
for t in T[:32]:
    a=m(t)[t['plen']-1:];assert len(a)==len(t['ids'])-t['plen'];s=a[4224+1-t['plen']:4224+1-t['plen']+2048];assert len(s)==2048;W[t['rid']]=(a/s.mean()).astype(np.float32);O[t['rid']]=np.ones(len(a),np.float32);b=np.sort(s)[::-1];q.append((s.mean(),(s>0).mean(),(s>1).mean(),b[:205].sum()/s.sum()))
print('price texts: mean need %.3f nats a token, share > 0 %.2f, share > 1 nat %.3f, share of all need in the top 10 %% of tokens %.2f'%tuple(np.mean(q,0)))
L={}
for t in T[32:]:
    i=int(t['rid'][4:]);s,P=M.gen(i);g=M.gold(s,P);off=[e for e in tok.encode(g,add_special_tokens=False).offsets];a=m(t)[t['plen']-1:];assert len(a)==len(off);last={};at=0;k=np.zeros(len(off),bool)
    for n,l in enumerate(g.split('\n')):
        c=P[n][0];b=at+l.index(': ')+2;e=b+l[l.index(': ')+2:].index(' ');u=[j for j,(x,y) in enumerate(off) if x<e and y>b]
        if c in last: L.setdefault('far' if n-last[c]>16 else 'mid' if n-last[c]>6 else 'near',[]).append(a[u].sum())
        k[u]=1;last[c]=n;at+=len(l)+1
    L.setdefault('rest',[]).append(a[~k].mean())
r={k:float(np.mean(v)) for k,v in L.items()};print('counters, need in nats: left number, value over 16 lines back %.2f, 7 to 16 %.2f, up to 6 %.2f; every other token %.3f'%(r['far'],r['mid'],r['near'],r['rest']),'| CHECK','PASS' if r['far']>=5*r['rest'] else 'FAIL')
for n,d in(('need',W),('ones',O)):
    f=M.D+f'E-0194/w{n}271.npz'
    if not os.path.exists(f): np.savez(f,**d)
