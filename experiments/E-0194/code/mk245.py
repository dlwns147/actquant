"""mk245.py (host): step 245, is the puzzle loss of an early state cut made while the ANSWER is written (new write error, can be undone by raising the width) or before it (content gone)? Named by three of four models in c173 (Opus first, Gemini, Fable): widths that may go up again.
Texts: every puzzle of XW at N8 .60 whose thinking closed (both seeds; 196 of 218), given up to and with </think>; then free under a new seed, the same in all arms. Tables of XW go on. From the first multiple of 128 after </think> (the engine steps only there; 0 to 127 tokens into an answer of 676, median):
  xS  nothing changes   xU  the 162 heads 2 -> 6 bit (+1.20 MB)   xA  every head below 6 bit -> 6 bit (ceiling)
Cap off in all arms (diagnosis; bytes over the cap are counted by read245.py)
FROZEN (right = graded right, closed, ended; paired, items bootstrap): xU - xS >= +8 with lower end > 0: THE ANSWER'S OWN WRITES carry it, a width that rises pays; < +3: dead, content was gone; else open. xA - xU >= +5: other heads too.
Forecast (lead): xS 76, xU 88, xA 90"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/';TE=248069
from verify245 import walk
T=json.load(open(SP+'q179c50V_hW1.json'));h0={k:v for k,v in T.items() if k not in('rows','mf')};W=None;rows=[]
for z in '01':
    d=json.load(open(SP+f'q179b60XW{z}.json'));E={x['rid']:x for x in d['rows']};assert all(d[k]==h0[k] for k in('plan','cmp','ub','mid','cells','drop','kvsign','kv2','cvt','plan2','cmp2'))
    for l in open(D+f'E-0194/b/q179b60XW{z}.jsonl'):
        x=json.loads(l);e=E[x['rid']]
        if e['meta']['task']=='math' or TE not in x['gen']: continue
        rows.append((e,x['gen'][:x['gen'].index(TE)+1],z))
print(len(rows),'texts')
def table(e,k,a):
    p=len(e['prompt_ids']);n=-(-(p+k+1)//128)*128;t={};w=[8]*768
    for m,v in e['meta']['tab']:
        t[m]={}
        if 'l' in v: t[m]['l']=v['l']
        if 'v' in v: raise SystemExit('v in X')
        q=[[b,[h for h in g]] for b,g in v.get('m',[])]
        if m<n:
            for b,g in q:
                for h in g: w[h]=b
        elif a!='S': q=[[b,[h for h in g if h not in up]] for b,g in q]      # a head raised for the answer is not lowered again
        q=[[b,8,g] for b,g in q if g]
        if q: t[m]['v']=q
        if m<n: up=[h for h in range(768) if (h in W0 if a=='U' else w[h]<6)] if a!='S' else []
    if a!='S': assert all(w[h]<6 for h in up),'not below 6';t.setdefault(n,{});t[n]['v']=[*t[n].get('v',[]),[6,8,up]];assert not {h for b,_,g in t[n]['v'][:-1] for h in g}&set(up)
    return [[m,t[m]] for m in sorted(t) if t[m]]
W0=set(next(v for _,v in rows[0][0]['meta']['tab'] if 'm' in v)['m'][0][1]);assert len(W0)==162
for a in 'SUA':
    R=[]
    for e,g,z in rows:
        k=len(g);m=dict(e['meta'],tab=table(e,k,a),M=1<<40,arm='s245x'+a,by='step 245');p=len(e['prompt_ids']);walk(m['tab'],h0['k0'],p,p+e['n_end'],m['M'],False)
        R.append(dict(e,rid=f"{e['group']}_245x{a}#{int(z)+1}",hist=g,t_b=k,seed=e['seed']+7919*3,meta=m))
    R.sort(key=lambda r:r['rid']);json.dump(dict(h0,mf=25,rows=R),open(SP+f'q179c50V_x{a}1.json','w'));print(a,len(R))
    if a=='U': Q=sorted(R,key=lambda r:len(r['hist']))[:6];json.dump(dict(h0,mf=6,rows=[dict(r,rid=r['rid']+'t') for r in Q]),open(SP+'q179c50V_xt.json','w'));print('smoke',[len(r['hist']) for r in Q])
