"""exit191.py: split the finishing rate into (statements of the final answer per 1,000 tokens) x (exit per statement). 296 maths texts of W5S open at 6,144 tokens,
gone on by W5S (own) or HX1017 (handover). A statement = a line that says the answer is the gold / its last stated value ("answer is", "Final answer", "the result is", "= gold" at line end);
runs of statements less than 60 tokens apart count once. Exit = </think> within 1,024 tokens after a statement. Also by order of the statement, and repetition of 12-grams."""
import json,glob,re,sys,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; s=open(X+'/E-0191/code/acc191.py').read(); exec(s[s.index('import json, os'):s.index("for a in ('EE'")])
own={}; ho={}; Tk=6144
for k in (0,1):
    for r in map(json.loads,open(f'out/d/W5S_{k}.jsonl')):
        if r['meta']['item'] in G: own[k,r['group']]=r
for f in glob.glob('/SSD/actquant_rloop/E-0191/out/ho_first/ho_[0-9]*.jsonl')+glob.glob(X+'/E-0191/calls/ho_out/ho_*.jsonl'):
    for r in map(json.loads,open(f)):
        m=r['meta']
        if m['P']=='W5S' and m['t']==Tk and m['item'] in G: ho[m['k'],r['group']]=r
D=lambda g:T.decode(g,skip_special_tokens=False)
ST=re.compile(r"(?:[Aa]nswer|[Rr]esult|value)\s*(?:is|=|:|seems to be|should be|remains|stays)|[Ff]inal\s+[Aa]nswer|\\boxed|(?:[Tt]he|[Tt]his|[Mm]y|[Ll]ogic|[Ss]olution|[Cc]alculation)[^.\n]{0,40}(?:is correct|is solid|holds|seems solid|is robust|is right|seems correct)")
FM=re.compile(r"[Ll]et(?:'s| me) (?:write|structure|present|formulate|draft)|I(?:'ll| will) (?:write|present|output|answer|provide|go with|state|stick)|(?:ready to|[Tt]ime to) (?:write|output|answer)|[Ff]inal [Aa]nswer|[Ff]inal (?:[Dd]ecision|[Oo]utput|[Ff]ormulation)")
def ev(g,rx):
    t=''; P=[]; toks=T.convert_ids_to_tokens(g)
    # character -> token by cumulative decode of blocks of 16
    c=[0]; txt=''
    for i in range(0,len(g),16): txt+=D(g[i:i+16]); c.append(len(txt))
    c=np.array(c); last=-999; o=[]
    for m in rx.finditer(txt):
        q=int(np.searchsorted(c,m.start(),'right')-1)*16
        if q-last>=64: o.append(q)
        last=q
    return o
rng=np.random.default_rng(0); keys=sorted(z for z in ho if z in own); items=sorted({own[z]['meta']['item'] for z in keys}); I={i:[z for z in keys if own[z]['meta']['item']==i] for i in items}
rows={}
for n,src in (('W5S',own),('HX',ho)):
    for z in keys:
        g=src[z]['gen'][Tk:]; e=g.index(248069) if 248069 in g else None; body=g[:e] if e is not None else g; r=dict(L=len(body),x=e is not None)
        for nm,rx in (('state',ST),('leave',FM)):
            o=ev(body,rx); r[nm]=o
        b=np.array(src[z]['gen'][:Tk+len(body)]); seen=set(); rep=[]
        for i in range(0,len(b)-12):
            h=tuple(b[i:i+12]); rep.append(h in seen); seen.add(h)
        r['rep']=float(np.mean(rep[Tk-12:])) if len(rep)>Tk else 0; rows[n,z]=r
def tab(K,nm,W=1024):
    o={}
    for n in ('W5S','HX'):
        R=[rows[n,z] for z in K]; Lt=sum(r['L'] for r in R); N=sum(len(r[nm]) for r in R); ex=sum(r['x'] and any(r['L']-q<=W for q in r[nm][-1:]) for r in R)
        o[n]=(1000*N/Lt, 100*ex/max(N,1), 1e4*sum(r['x'] for r in R)/Lt)
    return o
for nm in ('state','leave'):
    p=tab(keys,nm); B=[]
    for _ in range(1000):
        K=[z for i in rng.choice(items,len(items)) for z in I[i]]; q=tab(K,nm); B.append([np.log(q['HX'][j]/max(q['W5S'][j],1e-9)) for j in range(3)])
    print(nm,'| per 1,000 tokens, exit % per event, exits per 10,000 tokens:',{k:np.round(v,2).tolist() for k,v in p.items()},'log ratio HX/W5S',[round(float(np.log(p['HX'][j]/p['W5S'][j])),2) for j in range(3)],'95 %',np.percentile(B,[2.5,97.5],0).round(2).tolist())
    for n in ('W5S','HX'):
        a=[]
        for lo,hi in ((0,2),(2,5),(5,10),(10,20),(20,999)):
            N=X_=0
            for z in keys:
                r=rows[n,z]
                for j,q in enumerate(r[nm]):
                    if lo<=j<hi: N+=1; X_+= r['x'] and j==len(r[nm])-1 and r['L']-q<=1024
            a.append((N,round(100*X_/max(N,1),2)))
        print('  ',n,'by order of the event after the switch 1-2, 3-5, 6-10, 11-20, 21+: (events, exit %)',a)
for n in ('W5S','HX'): print(n,'12-gram seen before, share after the switch: median',round(float(np.median([rows[n,z]['rep'] for z in keys])),3),'finished',round(float(np.median([rows[n,z]['rep'] for z in keys if rows[n,z]['x']])),3))
