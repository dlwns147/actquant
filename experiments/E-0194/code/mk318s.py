"""mk318s.py (host; step 318, beside): MEASURED split of the real gradual queue's KL. Rows of q179c50V_fQ1..4 (20 texts, N4 .50 and N8 .50): E (exact reference), R, G as they stand + V = G's STATE steps with the KV left at 4 bit, K = G's KV steps with every head left at 8 bit + 8 slots. V and K hold more bytes than the cap (diagnosis only: M raised to 1 GB). -> q179c50V_fM1..4, ../info318s.json
READ (written before any output): share = V / G and K / G of total KL from G's first cut to G's end, paired by text; V + K against G tells the interaction. Forecast (price model): V .26, K .74 at N4; .16, .84 at N8. DECIDES: K / G >= .70 at both: the next method acts on when and which KV goes down (and on the state only for bytes); V / G >= .40 at one: the state format stays a lever there"""
import json,mk317e as E,mk179 as K9
I=json.load(open('../info317e.json'));J={}
def one(t,k,last): t=[[n,{q:v for q,v in e.items() if q==k}] for n,e in t];return E.with_k([x for x in t if x[1]],last)
for b in(1,2,3,4):
    D=E.load(f'q179c50V_fQ{b}');O=[]
    for x in D['rows']:
        a=x['meta']['arm'][5:]
        if a[0] not in 'ERG': continue
        O.append(x);J[x['rid']]=I[x['rid']]
        if a[0]!='G': continue
        p,L=len(x['prompt_ids']),x['n_end'];last=(p+L-1)//128*128
        for z,k in(('V','v'),('K','l')):
            t=one(x['meta']['tab'],k,last);rid=x['rid'].replace('_300gG','_300g'+z);assert rid!=x['rid'] and t;J[rid]=I[x['rid']];O.append(dict(x,rid=rid,meta=dict(x['meta'],tab=t,M=10**9,arm=f's300g{z}'+a[1:],by='step 318 s: one half of the steps of G')))
    n=f'q179c50V_fM{b}';print(n,len(O),'rows',[y['meta']['arm'] for y in O[:8]]);E.dump(E.path(n),dict(D,mf=len(O),rows=O),False)
json.dump(J,open('../info318s.json','x'))
