"""read36.py: why do puzzles fail at 7 MB with forgetting only while thinking (HPT) and not in HC / PT? Discordant texts of ZebraLogic: kind of failure, repeated tails, where; same puzzles as step 32 apart; discordance with the exact state"""
import json,numpy as np,collections
R='/SSD/actquant_rloop/E-0194/b/results/';J=lambda f:map(json.loads,open(f));B={}
for a in('HC','HPT','HET','PT','ET'):
    V={u['id']:u for u in J(R+f'pu_{a}_zebra.jsonl')};B[a]={w['id']:dict(g=w['gen_ids'],t=w['text'],cap=w['hit_cap'],ok=V[w['id']]['value']>0) for w in J(R+f'rows_{a}_zebra.jsonl')}
def rep(g,n=1500):          # share of the last n tokens' 32-grams seen earlier in the text; exact period of the tail
    s=set();h=0;k=0
    for i in range(0,len(g)-32):
        q=hash(tuple(g[i:i+32]))
        if i>=len(g)-n: k+=1;h+=q in s
        s.add(q)
    p=next((p for p in range(1,600) if len(g)>3*p and g[-2*p:]==g[-3*p:-p]),0);return h/max(k,1),p
def start(g):               # first position from which 90 % of the 32-grams were seen before
    s=set();f=[]
    for i in range(0,len(g)-32): q=hash(tuple(g[i:i+32]));f.append(q in s);s.add(q)
    f=np.array(f,float);c=np.cumsum(f[::-1])[::-1]/np.arange(len(f),0,-1);w=np.where(c>=.9)[0];return int(w[0]) if len(w) else -1
for a in('HC','HPT','HET','PT','ET'):
    x=B[a];c=[k for k in x if x[k]['cap']];r=[rep(x[k]['g']) for k in c];s=[start(x[k]['g']) for k in c];print(a,'n',len(x),'capped',len(c),'| tail an exact cycle',sum(p>0 for _,p in r),'| tail mostly repeated (>.5)',sum(q>.5 for q,_ in r),'| repeat begins, median',np.median([z for z in s if z>=0]) if any(z>=0 for z in s) else None,'| capped in </think> already',sum('</think>' in x[k]['t'] for k in c))
S=set(B['PT']);print('step 32 puzzles in common',len(S&set(B['HPT'])))
for a in('HC','HPT','HET','PT','ET'): x=B[a];I=[k for k in S if k in x];print('  same puzzles',a,len(I),'right %.1f cap %.1f'%(100*np.mean([x[k]['ok'] for k in I]),100*np.mean([x[k]['cap'] for k in I])))
L=sorted(k for k in B['HC'] if B['HC'][k]['ok'] and not B['HPT'][k]['ok']);print('HC right, HPT wrong',len(L),'reverse',sum(B['HPT'][k]['ok'] and not B['HC'][k]['ok'] for k in B['HC']))
for lo,hi in((0,3000),(3000,6000),(6000,17000)): I=[k for k in B['HC'] if lo<=len(B['HC'][k]['g'])<hi];print('HC length',lo,hi,len(I),{a:round(100*np.mean([B[a][k]['ok'] for k in I]),1) for a in('HC','HPT','HET')},{a+' cap':round(100*np.mean([B[a][k]['cap'] for k in I]),1) for a in('HC','HPT','HET')})
for k in [k for k in L if B['HPT'][k]['cap']][:5]: print('=== CAP',k,'len HC',len(B['HC'][k]['g']),'rep',rep(B['HPT'][k]['g']),'from',start(B['HPT'][k]['g']),'\n',B['HPT'][k]['t'][-900:])
for k in [k for k in L if not B['HPT'][k]['cap']][:4]: print('=== END',k,'len',len(B['HPT'][k]['g']),'think closed','</think>' in B['HPT'][k]['t'],'\n',B['HPT'][k]['t'][-700:])
