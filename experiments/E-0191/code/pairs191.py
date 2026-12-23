"""pairs191.py: reading material. Maths texts of W5S open at 6,144 where HX1017 (handover) finishes right and W5S does not finish. For each: prompt, gold, last 1,200 characters before the switch, W5S's continuation (first 1,500 characters, middle 700, last 700), HX1017's (first 1,500, last 900). Also counts over all 296: marker words per 1,000 tokens, first place where the gold appears as a stated result, times it is restated, in both continuations"""
import json,glob,re,sys,random,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; s=open(X+'/E-0191/code/acc191.py').read(); exec(s[s.index('import json, os'):s.index("for a in ('EE'")])
own={}; ho={}; Tk=6144
for k in (0,1):
    for r in map(json.loads,open(f'out/d/W5S_{k}.jsonl')):
        if r['meta']['item'] in G: own[k,r['group']]=r
for f in glob.glob('/SSD/actquant_rloop/E-0191/out/ho_first/ho_[0-9]*.jsonl')+glob.glob(X+'/E-0191/calls/ho_out/ho_*.jsonl'):
    for r in map(json.loads,open(f)):
        m=r['meta']
        if m['P']=='W5S' and m['t']==Tk and m['item'] in G: ho[m['k'],r['group']]=r
D=lambda g:T.decode(g,skip_special_tokens=False); ok=lambda r:r['stopped'] and right(D(r['gen']).split('</think>')[-1],G[r['meta']['item']]); cat=[]
MK=dict(wait=r'\b[Ww]ait\b',actually=r'\b[Aa]ctually\b',check=r"\b(?:[Cc]heck|[Vv]erify|[Dd]ouble-check)",alt=r'\b[Aa]lternatively\b',let=r"\b[Ll]et(?:'s| me| us)\b",so=r'\b(?:[Ss]o|[Tt]hus|[Hh]ence|[Tt]herefore)\b',final=r'\b[Ff]inal\b|\b[Aa]nswer\b',again=r'\b[Aa]gain\b|\b[Rr]e-?(?:check|read|calculate|evaluate|examine)')
S={}
for z in sorted(ho):
    a,b=own[z],ho[z]; ca,cb=D(a['gen'][Tk:]),D(b['gen'][Tk:]); g=nz(G[a['meta']['item']]); c=('R' if ok(b) else 'W' if b['stopped'] else 'U'); d=('R' if ok(a) else 'W' if a['stopped'] else 'U'); cat.append((z,d,c))
    pre=D(a['gen'][:Tk]); gp=lambda t:len(re.findall(r'(?:answer|result|=)[^.\n]{0,40}?(?<![\d.])'+re.escape(g)+r'(?![\d])',nz(t) if False else t.replace(' ','')))if len(g)<14 else -1
    for n,t,L in (('W5S',ca,a),('HX',cb,b)):
        w=t[:9000]; u=len(T(w)['input_ids'])/1000; S.setdefault((d+c,n),[]).append([len(re.findall(p,w))/u for p in MK.values()]+[gp(pre)>0,gp(w)/u])
from collections import Counter; print(Counter((d,c) for _,d,c in cat)); print('marks in the first 9,000 characters after the switch, per 1,000 tokens:',list(MK),'gold seen before switch, gold restated')
for k in sorted(S):
    if len(S[k])>=8: print(k,len(S[k]),np.mean(S[k],0).round(2).tolist())
P=[z for z,d,c in cat if d=='U' and c=='R']; random.Random(3).shuffle(P); o=[]
for n,z in enumerate(P[:12]):
    a,b=own[z],ho[z]; ca,cb=D(a['gen'][Tk:]),D(b['gen'][Tk:]); m=len(ca)//2
    o.append(f"\n\n######## CASE {n+1} {z[1]} seed {z[0]} | gold {G[a['meta']['item']]} | A goes on {len(a['gen'])-Tk} tokens, unfinished | B finishes right after {len(b['gen'])-Tk} tokens\n=== PROMPT\n{D(a['prompt_ids'])[-1200:]}\n=== SHARED TEXT, END (before token 6,144)\n{D(a['gen'][:Tk])[-1500:]}\n=== A, FIRST\n{ca[:1800]}\n=== A, MIDDLE\n{ca[m:m+900]}\n=== A, LAST\n{ca[-900:]}\n=== B, FIRST\n{cb[:1800]}\n=== B, LAST\n{cb[-1300:]}")
open(X+'/E-0191/calls/pairs_W5S.txt','w').write(''.join(o))
