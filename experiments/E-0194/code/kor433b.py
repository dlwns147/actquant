"""kor433b.py = kor433.py with the limit corrected (review 0102-1500 B1): a text cut by memory holds wall409 + 128 tokens, so it is counted when it ended within that (host, files only; p217): does lowering the KV cost ANSWERS when the state stays at 8 bit? KOR logic .50, Oz (KV 4 bit, never cut, step 409) - Ok (the method's KV cuts, step 432), both 60 slots, same prompts, seeds; 208 items x 2
Oz counted only if it ended at or before Ok's own wall (wall409_kp?.json, the method's last token). RULE, before any output: content gain = right among texts both ended, lower end > 0 and point >= 3: KV order work comes back; right by the wall upper 95 % end < 3: this route is parked; else open. A gain in endings alone is told as length"""
import json,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/';Q={q['id']:q['value'] for n in('kor409_kp','kor432') for q in json.load(open(B+n+'.score.json'))}
def load(a):
    o={}
    for t in '468':
        n=f'q179kp{t}{a}';P={r['rid']:r for r in json.load(open(SP+n+'.json'))['rows']};W=json.load(open(f'wall409_kp{t}.json'))
        with open(B+n+'.jsonl') as f:
            for l in f:
                q=json.loads(l);r=P[q['rid']];k=(r['meta']['item'],r['meta']['draw']);p=len(q['prompt_ids']);c=min(x for x,e in json.load(open(SP+'x')) ) if 0 else r['meta']['tab'][0][0]-p
                e=bool(q['stopped']) and len(q['gen'])<=W[str(p)]+128;o[k]=(e,e and Q[f'{a}#{k[0]}#{k[1]}']>0,q['gen'],W[str(p)],c,t)
    assert len(o)==416;return o
Z,K=load('Oz'),load('Ok');I=sorted({k[0] for k in K});g=np.random.default_rng(433);J=g.integers(len(I),size=(20000,len(I)))
m=lambda S,j:100*np.array([np.mean([S[i,k][j] for k in(0,1)]) for i in I],float)
for n,S in(('KV never cut',Z),('KV cut as the method',K)): print(n,'right by the wall %.1f ended %.1f'%(m(S,1).mean(),m(S,0).mean()))
for n,j in(('right',1),('ended',0)): d=m(Z,j)-m(K,j);print(n,'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[J].mean(1),(2.5,97.5))))
b={i:[100.*(Z[i,k][1]-K[i,k][1]) for k in(0,1) if Z[i,k][0] and K[i,k][0]] for i in I};s=np.array([sum(v) for v in b.values()]);c=np.array([len(v) for v in b.values()]);print('right, both ended (%d) %+.2f [%.2f, %.2f]'%(c.sum(),s.sum()/c.sum(),*np.percentile(s[J].sum(1)/c[J].sum(1),(2.5,97.5))))
x=[]
for k in K: a,b_=Z[k][2],K[k][2];n=min(len(a),len(b_));x.append(next((i for i in range(n) if a[i]!=b_[i]),n if len(a)!=len(b_) else 1<<20)>=K[k][4])
print('texts alike up to the first cut',sum(x),'of 416')
