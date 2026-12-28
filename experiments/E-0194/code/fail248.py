"""fail248.py (host): N16 .50 puzzles whose thinking does not close under XW: how they end, loops, X on the same item; and the frozen early look of step 248 (share of texts that close, N8 .60)"""
import json,collections,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';TE=248069;R=B+'results/side_'
def load(n):
    o={}
    for z in '01':
        T={r['rid']:(r['meta']['task'],r['n_end']) for r in json.load(open(D+f'E-0191/specs/{n}{z}.json'))['rows']}
        for l in open(B+f'{n}{z}.jsonl'):
            x=json.loads(l);g=x['gen'];t=g[-2048:];gr=collections.Counter(tuple(t[i:i+16]) for i in range(0,len(t)-16));o[x['rid'].split('_')[0]+'#'+str(int(z)+1)]=dict(task=T[x['rid']][0],n=len(g),stop=x['stopped'],lim=len(g)>=T[x['rid']][1],close=g.index(TE) if TE in g else None,rep=1-len(gr)/max(1,sum(gr.values())))
    return o
if __name__=='__main__':
    import sys
    for c in sys.argv[1:] or ('b60',):
        A={a:load(f'q179{c}{a}') for a in('X','XW','XC')+(('XE',) if __import__('os').path.exists(B+f'q179{c}XE1.jsonl') else ())}
        for a,v in A.items():
            for t in('math','zebra'): q=[x for x in v.values() if x['task']==t];k=[x['close'] for x in q if x['close'] is not None];print(c,a,t,len(q),'close %.1f %%'%(100*len(k)/len(q)),'median close',int(np.median(k)),'loops in the last 2,048 (rep > .5) among the rest',sum(x['rep']>.5 for x in q if x['close'] is None))
    X,W=load('q179c50X'),load('q179c50XW')
    for a,v in(('X',X),('XW',W)):
        q={k:x for k,x in v.items() if x['task']=='zebra' and x['close'] is None};print('c50',a,'puzzles not closed',len(q),'| stopped inside',sum(x['stop'] for x in q.values()),'| at the limit',sum(x['lim'] for x in q.values()),'| full memory',sum(not x['stop'] and not x['lim'] for x in q.values()),'| loop tails',sum(x['rep']>.5 for x in q.values()),'| X closed the same item+seed',sum(X[k]['close'] is not None for k in q),'| rep median %.2f'%np.median([x['rep'] for x in q.values()]))
    s=json.load(open(R+'q179c50X.json'))['rows'];w=json.load(open(R+'q179c50XW.json'))['rows'];print('closed under XW, zebra',sum(W[k]['close'] is not None for k in w if w[k]['task']=='zebra'),'median close X',np.median([x['close'] for x in X.values() if x['task']=='zebra' and x['close']]),'XW',np.median([x['close'] for x in W.values() if x['task']=='zebra' and x['close']]))
