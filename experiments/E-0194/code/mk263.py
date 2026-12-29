"""mk263.py (host): step 263, three probes of WHAT a score that may call a state cut a gain has to see (c179), N8 .50, 400 texts each. All on arm XG's design (step 262): everything outside the named heads follows XN's own table, bytes freed early stay unused, so only the named writes differ
 X6  the 162 long-memory heads at 6 bit from the prompt's end, then XN's own steps to 4 and 3 bit
 XL  the same 162 on XN's own steps until 2,048 new tokens, then 3 bit (late start)
 XJ  162 OTHER heads, own half life under 32 tokens, all ended at 2 bit by XN, matched one to one to the 162 by the token at which XN takes them to 3 bit (= X's price a byte): 3 bit from the prompt's end, then XN's step to 2 bit
FROZEN before any output (main grader, items bootstrap, by task beside), against XN 56.5 and XG 71.2:
 X6: gain kept if X6 - XN lower end > 0 and X6 - XG > -4: a score must then price 8 > 6 as a gain, small losses are enough; GONE if X6 - XN < +4: only 4 bit and lower; else between
 XL: the start does not matter if XL - XG > -4: one credit a width; the FIRST 2,048 tokens carry it if XL - XN < +4: the credit needs the start token
 XJ: WHICH heads does not matter if XJ - XN lower end > 0 and XJ - XG > -4: then no head score is needed for this gain, and none of c179's is built; the heads are special if XJ - XN < +4 : a score must find them
Forecast (lead): X6 62, XL 66, XJ 58"""
import json,os,numpy as np
from verify179 import walk
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';W0=set(int(h) for h in np.load(A+'E-0194/sets220.npz')['slow162']);half=np.load(A+'E-0194/feat217.npz')['half'];J=lambda t:json.loads(json.dumps(t))
def out(d,a,z): f=SP+f'q179b50{a}{z}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'))
def steps(tab): return [(n,h,w) for n,e in tab for w,g in e.get('m',[]) for h in g]
D={z:json.load(open(SP+f'q179b50XN{z}.json')) for z in '01'}
r0=sorted(D['0']['rows'],key=lambda y:len(y['prompt_ids']))[100];t3={};end={}
for n,h,w in steps(r0['meta']['tab']):
    end[h]=w
    if w<=3: t3.setdefault(h,n)
F=[h for h in range(768) if half[h]<32 and h not in W0 and end.get(h)==2];M=set()
for h in sorted(W0,key=lambda h:(t3[h],h)):
    k=min((f for f in F if f not in M),key=lambda f:(abs(t3[f]-t3[h]),f));M.add(k)
q_=lambda s:np.percentile([t3[h]-len(r0['prompt_ids']) for h in s],[0,25,50,75,100]).astype(int).tolist()
print('fast candidates',len(F),'| XN takes to 3 bit at (new tokens, quartiles): the 162',q_(W0),'matched',q_(M),'| half life median',np.median(half[list(W0)]),np.median(half[list(M)]));np.save(A+'E-0194/set263.npy',np.array(sorted(M)))
def new(tab,p,S,w0,start):
    s0=p if start==0 else -(-(p+start)//128)*128;ev={};now={}
    for n,e in tab: ev.setdefault(n,{}).update({k:v for k,v in e.items() if k!='m'})
    st=[(n,h,w) for n,h,w in steps(tab) if h not in S or n<s0 or w<w0];before={h:8 for h in S}
    for n,h,w in st:
        if h in S and n<s0: before[h]=min(before[h],w)
    st+=[(s0,h,w0) for h in S if before[h]>w0]
    for n,h,w in st: ev.setdefault(n,{}).setdefault('_',{}).setdefault(w,[]).append(h)
    t=[]
    for n in sorted(ev):
        e=dict(ev[n]);m=e.pop('_',None)
        if m: e={'m':[[w,sorted(g)] for w,g in sorted(m.items(),reverse=True)],**e}
        if e: t.append([n,e])
    return t
R={}
for a,S,w0,s in (('X6',W0,6,0),('XL',W0,3,2048),('XJ',M,3,0)):
    for z in '01':
        d=J(D[z]);done={}
        for r in d['rows']:
            p=len(r['prompt_ids']);q=r['meta']
            if p not in done:
                t=new(q['tab'],p,S,w0,s);last={}
                for n,h,w in steps(t): assert w<last.get(h,8),(a,n,h,w);last[h]=w
                l0={}
                for n,h,w in steps(q['tab']): l0[h]=w
                assert last=={**l0,**{h:min(l0.get(h,8),w0) for h in S}}
                y0,y=(walk(J(x),p,p+12288,q['M'],every=False) for x in(q['tab'],t));assert max(y)==max(y0),(max(y),max(y0));R.setdefault(a,[]).append(max(y)-p);done[p]=t
            q['tab']=done[p];q['arm']=q['arm'][:-1]+a[1];q['by']=f'{a} of mk263.py on the table of XN';r['rid']=r['rid'].replace('b50XN','b50'+a);assert 'b50'+a in r['rid']
        out(d,a,z)
print({a:int(np.median(v)) for a,v in R.items()})
