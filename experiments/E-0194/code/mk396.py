"""mk396.py [write] (host): step 396, the branch of i31 'Og - Ob >= 3 above 0 -> our KV price is the part of the score that earns answers' (step 391: +3.50 [0.7, 6.4], met by a little, no gain on the counters). .50, 8K (u50) and 16K (v50), 200 items x 2 seeds each
 Ow  Og's state cuts, KV one unit at a time in the order of PM-KVQ's OWN MEASURED SENSITIVITY (2505.18610: |gradient x (exact - code)|, sens368b.jsonl, the paper's pairing, a value a layer, role, width; the next cut = the least added sensitivity; every cut frees the same bytes; heads of a layer in their order). The strongest published KV order in OUR queue
 Ox  = Ob (PM-KVQ's plain layer order) with new sampling seeds (+5,000,000) | Ov at 16K = Og with new seeds (8K's is step 389)
RDKV (2605.08317), named in the branch, is left out: its unit is the token position, out of scope by the user's word
FROZEN 2027-01-01 08:4x before output, whole right rate, 8K + 16K pooled, items resampled, 95 %:
 (1) CONFIRMATION of step 391: Ov - Ox (new draws only) told by itself; the claim is kept if (Og + Ov) - (Ob + Ox) is above 0 with its interval AND Ov - Ox >= 1.5; else withdrawn
 (2) mean(Og, Ov) - Ow >= 3 with its interval above 0 = our KV price beats the published sensitivity in the same queue: a contribution of the score. Upper end < 3 = the published sensitivity is enough, our price is retired as an order. Else open: one more sample of Ow, then no more
Forecast (lead): (1) +2.5, (2) +2"""
import json,sys,numpy as np
import mk391 as A
from mk391 import K9,V,S,J
P=json.load(open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/sens368b.jsonl'))['paper'];s={(r,w,l):P[r][str(w)][l] for r in'KV' for w in(4,3,2) for l in range(8)}
def order():
    lv={(l,r):4 for l in range(8) for r in'KV'};o=[]
    while any(v>2 for v in lv.values()):
        l,r=min((k for k in lv if lv[k]>2),key=lambda k:s[k[1],lv[k]-1,k[0]]-s[k[1],lv[k],k[0]]);lv[l,r]-=1;o+=[(('KV'.index(r))*32+l*4+h,lv[l,r]) for h in range(4)]
    return o
SO=order();assert len(SO)==128==len(set(SO))
if __name__=='__main__':
    n=lambda O:[f"{'KV'[i//32]}{i%32//4}>{w}" for i,w in O[::4]];print('sensitivity order (layer, 4 heads each):',n(SO))
    def seeds(c,a,b,k):
        D=json.load(open(f'{K9.SP}/q179{c}{a}{k}.json'))
        for x in D['rows']: assert x['rid'].count('79'+c+a)==1;x['rid']=x['rid'].replace('79'+c+a,'79'+c+b);x['seed']=int(x['seed'])+5000000;x['meta'].update(arm='d79'+c+b,label='step396')
        return D
    out={('u50','Ox',k):seeds('u50','Ob','Ox',k) for k in'01'}|{('v50','Ox',k):seeds('v50','Ob','Ox',k) for k in'01'}|{('v50','Ov',k):seeds('v50','Og','Ov',k) for k in'01'}
    for c in('u50','v50'):
        memo={};T=[]
        for k in'01':
            D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));B={x['meta']['item']:x['meta']['tab'] for x in json.load(open(f'{K9.SP}/q179{c}Ob{k}.json'))['rows']}
            for y in D['rows']:
                m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
                if key not in memo:
                    og={n:{h:w for w,g in e.get('m',[]) for h in g} for n,e in m['tab']};e,r=A.build(og,SO,p,L,m['M']);t=J(S.table(e,'Q'));w,w0,w1=(V.walk(x,p,p+L,m['M'],False,False) for x in(t,m['tab'],B[m['item']]));memo[key]=t;assert abs(max(w)-r)<=128 and max(w)<=p+L,(max(w),r,p,L)
                    d=lambda a,b:np.mean([[a[n][1][i]!=b[n][1][i] for i in range(64)] for n in a if n in b]) if isinstance(a[next(iter(a))][1],(list,tuple,np.ndarray)) and len(a[next(iter(a))][1])==64 else float('nan')
                    T.append((r-p,max(w0)-p,next(n for n,e in t if 'l' in e)-p,sum(w[n][2][2] for n in w)/max(1,sum(w0[n][2][2] for n in w0)),d(w,w0),d(w,w1)))
                assert y['rid'].count('79'+c+'Og')==1;y['rid']=y['rid'].replace('79'+c+'Og','79'+c+'Ow');m.update(tab=memo[key],arm='d79'+c+'Ow',label='step396',by="step 396: Og's state cuts, KV one by one by PM-KVQ's measured layer sensitivity")
            out[c,'Ow',k]=D
        print(c,len(memo),'tables: reach Ow %d, Og %d, first KV cut %d, 2-bit unit-tokens / Og %.2f, share of unit-tokens at another width than Og %.3f, than Ob %.3f'%tuple(np.mean(T,0)))
    for(c,a,k),D in out.items():
        if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179{c}{a}{k}.json','x'))
        print(c,a,k,len(D['rows']),D['rows'][0]['rid'],D['rows'][0]['seed'])
