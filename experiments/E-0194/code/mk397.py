"""mk397.py [write] (host): step 397 (p190's control, before step 396 may be read as 'our PRICE'): is it WHICH KV head goes down, or only how many K and V units stand at each width when? In all schedules, when 32 KV cuts are made, Og has cut 25 to 26 V units and 5 to 6 to 2 bit, PM-KVQ's order 16 to 18 V and none to 2 bit: a rule 'values first, few of them deep' could give the same gain
Arm Oy = Og's table with the KV heads permuted, K among K, V among V (mk273.py's control): same tokens, widths, bytes, state cuts, reach, prompts, seeds. A permutation of its own for each sample (seeds 3970, 3971), so no single lucky one decides. .50, 8K (u50) and 16K (v50), 200 items x 2 seeds each
FROZEN before output, whole right rate, pooled, items resampled, 95 %, Og side = mean of Og and Ov (step 396):
 mean(Og, Ov) - Oy >= 3 with its interval above 0 = the head-level KV ranking earns it. Upper end < 3 = ranking heads is not needed: what is left is the K / V split and how deep, a simpler rule; the search goes there. Else open, told so, no more samples
 told beside: how much of the gap is texts that end (user: ending sooner is not credited to allocation), right among the pairs that both end
Forecast (lead): +1.5"""
import json,sys,numpy as np,mk179 as K9,verify179 as V
PR=[np.r_[g.permutation(32),32+g.permutation(32)] for g in map(np.random.default_rng,(3970,3971))]
for c in('u50','v50'):
    for k in'01':
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));Q=PR[int(k)];memo={}
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                t=json.loads(json.dumps(m['tab']));n=0
                for _,e in t:
                    if 'l' in e:
                        z=[]
                        for R,l,h,w in e['l']: i=int(Q[K9.num(R,l,h)]);z.append(['KV'[i//32],i%32//4,i%4,w]);n+=1;assert z[-1][0]==R and K9.num(*z[-1][:3])==i
                        e['l']=z
                a,b=(V.walk(x,p,p+L,m['M'],False,False) for x in(t,m['tab']));assert a==b and n>32;memo[key]=t
            assert y['rid'].count('79'+c+'Og')==1;y['rid']=y['rid'].replace('79'+c+'Og','79'+c+'Oy');m.update(tab=memo[key],arm='d79'+c+'Oy',label='step397',by='step 397: Og with KV heads permuted inside K and inside V')
        if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179{c}Oy{k}.json','x'))
        print(c,k,len(D['rows']),len(memo),'tables, bytes and width counts = Og at every token',D['rows'][0]['rid'],'moved',int((Q!=np.arange(64)).sum()))
