"""why112b.py (post hoc, container): the 16 finished puzzles of KI with wrong cells against the gold table: slips of copying (a value that is not in the puzzle) or wrong deductions? And enforced answers. And I7's widths on the 58 heads."""
import sys,os,io,contextlib
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
b=io.StringIO()
with contextlib.redirect_stdout(b): from why112 import *
nz=lambda s:re.sub(r'[^a-z0-9]','',str(s).lower());pr={x['group']:x for k in range(8) for x in Q.rd(f'bd9KI_{k:02d}')['rows']}
def cells(s,g):
    o=json.JSONDecoder().raw_decode(s[s.find('{'):])[0]['solution'];h=g['header'];bad=[]
    for i,r in enumerate(g['rows']):
        q=o.get(f'House {i+1}',{});q={nz(a):b for a,b in q.items()} if isinstance(q,dict) else {}
        for a,w in list(zip(h,r))[1:]:
            v=q.get(nz(a),'MISSING')
            if nz(v)!=nz(w): bad.append((i+1,a,v,w))
    return bad
allv=lambda g:{nz(v) for r in g['rows'] for v in r[1:]}
for k in z:
    for a in ("KI","KB"):
        if K[a][k]!="wrong cells": continue
        x=T[a][k];g=x["gold"]
        if cells(body(x),g): continue
        s=body(x);o=json.JSONDecoder().raw_decode(s[s.find("{"):])[0]["solution"];h=g["header"]
        d=[(i+1,c,(o.get(f"House {i+1}") or {}).get(c,"NOKEY"),w) for i,r in enumerate(g["rows"]) for c,w in list(zip(h,r))[1:] if (o.get(f"House {i+1}") or {}).get(c,"NOKEY")!=w]
        print(a,k[1],"strict differences",d[:4],"keys",list(o)[:6],"| body tail",repr(s[-60:]))
raise SystemExit
for k in z:
    if K['KI'][k]!='wrong cells': continue
    x=T['KI'][k];g=x['gold'];bad=cells(body(x),g);out=[y for y in bad if nz(y[2]) not in allv(g)];th=x['text'].split('</think>')[0];n['value not in the puzzle' if out else 'other']+=1
    print(k[1],len(g['rows']),'houses, wrong',len(bad),'cells; values not in the puzzle',[(y[2],y[3]) for y in out][:3],'| tokens',U['KI'][k]['n_gen'],'KB',U['KB'][k]['n_gen'],'| others',[y for y in bad if y not in out][:2])
print(dict(n))
Z=np.stack([P[p] for p in('HX1017','A2','DB7')]).min(0)>=6;print('the 58 heads: widths 2 3 4 6 8 in',{p:[int((b[Z]==w).sum()) for w in(2,3,4,6,8)] for p,b in P.items()});print('layer 0 widths',{p:b[0].tolist() for p,b in P.items() if p in('HX1017','I7','G8')})
for a in('KI','KB'):
    f=json.load(open(od+('d109x_forced.json' if a=='KI' else 'd107_forced.json')))['forced'][a];print(a,'enforced answers, puzzles right',sum(v>0 for k,v in f.items() if k[0]=='z'),'of',sum(k[0]=='z' for k in f))
