"""mk262.py (host): step 262, the two follow-ups of partner p126, N8 .50, 400 texts each, sent before 260 / 261 are read (cards free)
 XG  the 162 long-memory heads at 3 bit from the prompt's end (as XF3), EVERYTHING ELSE exactly on XN's table; the bytes freed early stay unused. XF3 - XG = what XF3 gains because its early bytes postpone the other cuts; XG - XN = the early 3-bit writes themselves
 XQ  = XP (state heads shuffled) with layer-0 heads 16 and 17 held to X's own steps (known exception, step 239: 419 nats at 4 bit against 9.8 at 6): X - XQ = the ranking beyond that exception
FROZEN before any output (main grader, items bootstrap, by task beside): EARLY WRITES if XG - XN lower end > 0 and |XF3 - XG| point < 4; POSTPONED CUTS if XF3 - XG lower end > 0 and XG - XN < 4; else both or open. This replaces step 261's line "XN - X < +4 = the early cut": XN also pushes 53 other heads to 2 bit, so a small XN gain says nothing about forgetting. FLOOR line of 261 stays
 X - XQ lower end > 0: the ranking is credited beyond the exception; else only 'two heads must stay at 6 bit or more'
Forecast (lead): XG 70, XN 63; XQ 55"""
import json,os,numpy as np
from verify179 import walk
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=set(int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']);J=lambda t:json.loads(json.dumps(t))
def out(d,a,z): f=SP+f'q179b50{a}{z}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'))
R=[]
for z in '01':
    d=json.load(open(SP+f'q179b50XN{z}.json'));done={}
    for r in d['rows']:
        p=len(r['prompt_ids']);q=r['meta'];M=q['M']
        if p not in done:
            t=[[p,{'m':[[3,sorted(W0)]]}]];last={}
            for n,e in q['tab']:
                for w,g in e.get('m',[]):
                    for h in g:
                        if h in W0: last[h]=w
                e2={k:v for k,v in e.items() if k!='m'};m=[[w,[h for h in g if h not in W0]] for w,g in e.get('m',[])];m=[x for x in m if x[1]]
                if m: e2={'m':m,**e2}
                if e2: assert n>p;t.append([n,e2])
            assert set(last.values())=={3} and len(last)==162;y0,y=(walk(J(x),p,p+12288,M,every=False) for x in(q['tab'],t));assert max(y)==max(y0);R.append((max(y0)-p,max(y)-p));done[p]=t
        q['tab']=done[p];q['arm']=q['arm'][:-1]+'G';q['by']='162 heads at 3 bit at once, the rest on the table of XN';r['rid']=r['rid'].replace('b50XN','b50XG');assert 'b50XG' in r['rid']
    out(d,'XG',z)
    d=json.load(open(SP+f'q179b50X{z}.json'));o=[h for h in range(768) if h not in(16,17)];s=np.random.default_rng(2620+int(z)).permutation(o).tolist();P=dict(zip(o,s));P.update({16:16,17:17});assert sorted(P.values())==list(range(768));c={}
    for r in d['rows']:
        q=r['meta'];p=len(r['prompt_ids']);k=json.dumps(q['tab']);t=[[n,{a:([[w,sorted(P[h] for h in g)] for w,g in v] if a=='m' else v) for a,v in e.items()}] for n,e in q['tab']]
        if k not in c: c[k]=1;a,b=(walk(J(y),p,p+12288,q['M'],every=False) for y in(q['tab'],t));assert a==b
        q['tab']=t;q['arm']+='Q';q['by']='X, state heads shuffled but 16, 17 of layer 0';r['rid']=r['rid'].replace('b50X','b50XQ')
    out(d,'XQ',z)
print('held (new tokens) XN, XG',np.median(np.array(R),0).astype(int))
