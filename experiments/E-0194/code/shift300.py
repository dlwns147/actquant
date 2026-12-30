"""shift300.py (host, no GPU): do prices taken under fill change WHEN the KV is cut (round i13, Gemini: kill if < 15 % of the KV 3 > 2 cuts come >= 512 tokens later), from specs with fill: F = X's prices, P / G = new prices"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
def cuts(r,p,kv):
    o={}
    for n,e in r['meta']['tab']:
        if kv:
            for a,l,h,w in e.get('l',[]): o[(a,l,h,w)]=n-p
        else:
            for w,q,h in e.get('v',[]):
                for i in h: o[(i,w)]=n-p
    return o
def cmp(A,B,nm):
    d={3:[],2:[]};late=[];st=[]
    for g in A:
        a,b=(cuts(x,len(x['prompt_ids']),1) for x in(A[g],B[g]))
        for k in set(a)&set(b):
            if k[0]=='K' and k[1:]==(0,0,3) and 0: continue
            d[k[3]].append(b[k]-a[k])
        s=[{},{}]
        for q,x in enumerate((A[g],B[g])):
            for (i,w),n in cuts(x,len(x['prompt_ids']),0).items(): s[q][i]=min(w,s[q].get(i,9))
    print(nm,'texts',len(A),{f'KV > {w} bit':'mean shift %+.0f tokens, >= 512 later %.0f %%, >= 512 earlier %.0f %% (of %d)'%(np.mean(v),100*np.mean(np.array(v)>=512),100*np.mean(np.array(v)<=-512),len(v)) for w,v in d.items()})
R=lambda f:{x['group']:x for x in json.load(open(D+f+'.json'))['rows']}
for c in 'HK': cmp(R('q179t69F'+c),R('q179t69P'+c),'counters '+{'H':'.50','K':'.60'}[c])
A={};B={}
for k in range(1,9):
    for x in json.load(open(D+f'q179c50V_fG{k}.json'))['rows']:
        a=x['rid'].split('_300g')[1]
        if a[0] in 'FG' and a[1:3] in('N4','N8'): {'F':A,'G':B}[a[0]].setdefault(a[1:3],{})[x['group']]=x
for n in('N4','N8'): cmp(A[n],B[n],'real queue '+n)
