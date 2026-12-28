"""tok226b.py ARM.. (container, CPU): second look, puzzles and maths of the calibration forks (diagnosis; gold only to name the failure).
 (1) after </think>: tokens written, ended?, the written solution's cells right (parsed 'House k': {..}), and the LAST claims of the thinking before </think> right?  -> is the wrong grid made in the thinking or while writing the answer
 (2) entropy and log p(chosen) by kind of token in the first 2,048 tokens after the fork: digit (house, clue numbers), attribute value (first token of a puzzle's value), line start, other
 (3) share of tokens with entropy > 1 nat, and p(chosen) < .5"""
import json,sys,re,os,numpy as np
from multiprocessing import Pool
import tok226 as K
def one(a):
    n,x=a;f=x['t_b'];g=x['gen'];m=x['meta'];st=np.array(x['st'],float)[-(len(g)-f):];cl=next((i for i in range(f,len(g)) if g[i]==K.TE),None);r=dict(arm=n[-3:-1],rid=x['group'],sd=n[-1],task=m['task'],stopped=bool(x['stopped']),after=None if cl is None else len(g)-cl)
    e=min(f+2048,len(g) if cl is None else cl);tk=[K.T.id_to_token(t) or '' for t in g[f:e]];vals=set()
    if m['task']!='math':
        G=m['gold'];G=eval(G) if isinstance(G,str) else G;hv={(j,v.lower()):int(q[0]) for q in G['rows'] for j,v in enumerate(q[1:])};N=len(hv);vs={v for _,v in hv}
        for v in vs:
            for w in(' '+v,' '+v.capitalize(),v,v.capitalize()): 
                q=K.T.encode(w,add_special_tokens=False).ids
                if q: vals.add(q[0])
        if cl is not None:
            s=K.T.decode(g[cl:]);i=s.rfind('"solution"');b=s[i:] if i>=0 else '';ok=tot=0
            for h,c in re.findall(r'"House\s*(\d)"\s*:\s*\{([^}]*)\}',b):
                for j,(k,v) in enumerate(re.findall(r'"([^"]+)"\s*:\s*"([^"]*)"',c)): tot+=1;ok+=hv.get((j,v.lower().strip()))==int(h)
            r.update(cells=N,tot=tot,ok=ok);th=K.T.decode(g[:cl]);amb={v for v in vs if sum(q==v for _,q in hv)>1};last={};V=re.compile(r'\b('+'|'.join(map(re.escape,sorted(vs-amb,key=len,reverse=True)))+r')\b',re.I)
            for ln in th.split('\n'):
                hs={int(q) for q in K.H.findall(ln)};w={q.lower() for q in V.findall(ln)}
                if len(hs)==1 and w and not re.search(r'\bnot\b|≠|neq|!=|\?.*\?|\bif\b|either|\bor\b|cannot',ln,re.I):
                    for v in w: last[v]=next(iter(hs))
            r['th']=float(np.mean([last.get(v)==h for (_,v),h in hv.items() if v not in amb]))
    kd=np.array([1 if re.fullmatch(r'[ĠH]*\d',t) else 2 if g[f+i] in vals else 3 if i and 'Ċ' in tk[i-1] else 0 for i,t in enumerate(tk)]);z=st[:len(tk)]
    r['k']=[[int((kd[:len(z)]==c).sum()),float(z[kd[:len(z)]==c,3].sum()),float(z[kd[:len(z)]==c,0].sum())] for c in range(4)];r['hi']=float((z[:,3]>1).mean()) if len(z) else None;r['lowp']=float((z[:,0]<np.log(.5)).mean()) if len(z) else None
    r['e2']=float(z[:,3].mean()) if len(z)>256 else None;return r
if __name__=='__main__':
    out=[]
    for sd in '12':
        for a in sys.argv[1:]:
            n=f'q179c50V_{a}{sd}'
            with Pool(8) as P: out+=list(P.imap_unordered(one,((n,x) for x in K.texts(n)),chunksize=4))
    json.dump(out,open(K.B+'results/tok226b.json','w'))
