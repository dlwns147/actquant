"""loop194.py ARMS: what do unfinished texts do? Maths prompts, thinking tokens only. rep(t) = the 16 tokens ending at t stood earlier in the thinking. Per arm: share of repeated tokens by 2,048-token block among texts still thinking there, texts whose last 1,024 tokens are >= 90 % repeated (loop), restarts (paragraphs opening with wait / let me / check / actually ...) per 1,000 tokens; the same prompt and seed against exact"""
import json,os,sys,re,numpy as np
from multiprocessing import Pool
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');G=json.load(open(R+'E-0191/specs/gold_math.json'));RS=re.compile(r'\n\s*(?:\*\s*)?(?:wait|hmm|let me|let\'s|double|actually|alternatively|one more|check|hold on|but wait|okay|ok,|re-?)',re.I)
def files(a,k):
    f={'EX':R+f'E-0190/out/d/EE_{k}.jsonl','RSR':R+f'E-0190/out/d/RSR_{k}.jsonl','DBR':R+f'E-0190/out/d/DBR_{k}.jsonl','W5S':R+f'E-0190/out/d/W5S_{k}.jsonl'}.get(a,R+f'E-0191/out/f/f{a}_{k}.jsonl');h=[f[:-6]+x+'.jsonl' for x in 'ab'];return [f] if os.path.exists(f) else h
def one(x):
    a,k=x;o={}
    for f in files(a,k):
        for l in open(f):
            i=l.find('"st": [');e=l.rindex('"stopped"');r=json.loads(l[:i]+l[e:] if i>=0 else l)
            if r['meta']['item'] not in G: continue
            g=r['gen'];c=248069 in g;t=g[:g.index(248069)] if c else g;n=len(t);seen={};rep=np.zeros(n,bool);nov=0
            for j in range(16,n+1):
                w=tuple(t[j-16:j]);rep[j-1]=w in seen;seen.setdefault(w,j)
            s=T.decode(t);o[r['group'],k]=dict(c=c,n=n,b=[float(rep[u:u+2048].mean()) if n>=u+1024 else None for u in range(0,16384,2048)],loop=bool(not c and n>2048 and rep[-1024:].mean()>=.9),end=float(rep[-1024:].mean()),rs=1000*len(RS.findall(s))/max(n,1),on=int(next((u for u in range(0,n-1023,256) if rep[u:u+1024].mean()>=.9),-1)))
    return a,o
if __name__=='__main__':
    A=sys.argv[1:];Z={}
    with Pool(8) as p:
        for a,o in p.imap(one,[(a,k) for a in A for k in(0,1)]): Z.setdefault(a,{}).update(o)
    json.dump({a:{f'{g}|{k}':v for (g,k),v in z.items()} for a,z in Z.items()},open(R+'E-0194/loop.json','w'));K=sorted(set.intersection(*[set(z) for z in Z.values()]));print('texts',len(K))
    for a in A:
        z=[Z[a][k] for k in K];b=lambda u,f:[x['b'][u] for x in z if f(x) and x['b'][u] is not None];U=[x for x in z if not x['c']];print(f"{a:4} closed {np.mean([x['c'] for x in z])*100:.1f} % | unfinished: loop {np.mean([x['loop'] for x in z])*100:.1f} % of all texts, not loop {np.mean([not x['c'] and not x['loop'] for x in z])*100:.1f} % | repeated share by 2,048 block, all still thinking",[round(float(np.mean(b(u,lambda x:1))),2) for u in range(8)],'| restarts per 1,000 tokens',round(float(np.mean([x['rs'] for x in z])),2),'| loop onset, median',int(np.median([x['on'] for x in U if x['on']>=0] or [-1])))
    e=[Z[A[0]][k] for k in K]
    for a in A[1:]: z=[Z[a][k] for k in K];print(a,'exact looped -> closed',round(100*np.mean([y['c'] for x,y in zip(e,z) if x['loop']]),1),'loop again',round(100*np.mean([y['loop'] for x,y in zip(e,z) if x['loop']]),1),'n',sum(x['loop'] for x in e),'| exact open without loop -> closed',round(100*np.mean([y['c'] for x,y in zip(e,z) if not x['c'] and not x['loop']]),1),'n',sum(not x['c'] and not x['loop'] for x in e),'| exact closed -> closed',round(100*np.mean([y['c'] for x,y in zip(e,z) if x['c']]),1))
