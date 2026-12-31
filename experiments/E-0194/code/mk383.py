"""mk383.py (host): step 383, round i29. IS OUR SCORE NEEDED FOR THE REACH, OR DOES THE PUBLISHED HEAD COST GIVE THE SAME ANSWERS? arm Og = arm Op (our method: stored-path price, one queue, plain state code) at .50, 8K and 16K, token for token the same rule, KV cuts, cap, times and state bytes (never fewer freed than Op at any token); only WHICH state head goes down next, and how far, is taken from GGA+PW's own Eq. 8 cost (calib152.npz, mkw322.gga_queue), as step 330 did on the counters
FROZEN 01-01 03:1x, before output: right % over 200 items x 2 seeds a cell, items resampled with both seeds. M = 3. Op - Og, pooled over 8K and 16K: point >= 3 and the 95 % interval above 0 = our head score shows in answers; upper end < 3 = the claim 'our head score gives more right answers' is retired in this setting, the method keeps one queue over both memories and the published head cost is as good; else not shown, told so, no more seeds. Beside: each cell, maths and puzzles, the split at the 5-bit form's length limit
Known before: heads shuffled -12.0 [-17.8, -6.2] at 8K .50 (r3541, older code), so an order is needed; our order / GGA's in KL .902 at 8K .50; on counters +0.41 [-0.50, 1.32] (r4334). Forecast (lead): +1 to +3, a tie is likelier"""
import json,sys,numpy as np,mkw322 as W,mk179 as K9,verify179 as V
O=W.gga_queue();by=lambda v:sum(K9.c(int(x)) for x in v)
def follow(tab):
    g,w,i,T=np.full(768,8),np.full(768,8),0,[];bg=bw=by(g)
    for n,e in tab:
        assert set(e)<={'m','l'}
        for v,hs in e.get('m',[]):
            for h in hs: assert v<g[h];bg+=K9.c(v)-K9.c(int(g[h]));g[h]=v
        new={}
        while bw>bg: h,a,b=O[i];i+=1;assert w[h]==a;bw+=K9.c(b)-K9.c(a);w[h]=b;new[h]=b
        x={}
        if new: x['m']=[[u,sorted(int(h) for h,v in new.items() if v==u)] for u in(6,4,3,2) if u in new.values()]
        if 'l' in e: x['l']=e['l']
        if x: T.append([n,x])
    return T,W.differ(g,w)
for c in('u50','v50'):
    for k in '01':
        D=json.load(open(f'{K9.SP}/q179{c}Op{k}.json'));R=[];memo={}
        for x in D['rows']:
            m=x['meta'];p,L=len(x['prompt_ids']),x['n_end'];q=json.dumps(m['tab'])+f'|{p}|{L}|{m["M"]}'
            if q not in memo:
                T,d=follow(m['tab']);a,w=(V.walk(t,p,p+L,m['M'],False,False) for t in(m['tab'],T));assert max(w)==max(a) and all(w[n][0]<=a[n][0] and w[n][2]==a[n][2] for n in a),(x['rid'],max(a),max(w));memo[q]=T,d,max(a[n][0]-w[n][0] for n in a)
            assert x['rid'].count('79'+c+'Op')==1;y=json.loads(json.dumps(x));y['rid']=x['rid'].replace('79'+c+'Op','79'+c+'Og');y['meta'].update(tab=memo[q][0],arm='d79'+c+'Og',label='step383',by="step 383: Op's KV cuts and state bytes, heads in GGA+PW's own order",price='calib152');R.append(y)
        print(c+k,len(R),'rows',len(memo),'tables; freed bytes at other heads %.1f %%; at most %d bytes below Op'%(100*np.mean([d for _,d,_ in memo.values()]),max(z for *_,z in memo.values())))
        if 'show' not in sys.argv: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=R),open(f'{K9.SP}/q179{c}Og{k}.json','x'))
