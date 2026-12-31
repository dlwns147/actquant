"""mk336.py (host): step 336 (round i24, Claude's attribution): which cuts of our queue G cost the content lost on the counters? Qwen3.5-4B, the 100 new counter texts of step 318, fill rule, .50, same seeds.
q179ks8G (S8) = G's KV cuts at G's moments, every state head at 8 bit to the end | q179kk4G (K4) = G's state cuts at G's moments, KV at 4 bit to the end. Both break the memory limit ON PURPOSE (ideal parts, a cause test, no method, not in any main table). Every text is stopped where G's memory was full (10,881 new tokens, all 100 texts), so reach is equal.
FROZEN 12-31 13:2x (plan.md) before output, on right lines paired by text, bootstrap over texts, lines both arm and G wrote:
  arm - G >= +1.9 (half of uncompressed - G there, +3.8 [1.3, 6.7]) with the interval above 0 = that part is the lever: K4 -> the KV price unit by unit and its repair; S8 -> the 2-bit state codec and the width mix
  both upper ends < +1.5 = neither alone; next is the floor of the lowest setting (contribution 2). Else open
Told beside: all lines up to the stop, fresh errors, S8 + K4 against uncompressed - G (do the parts add?). Forecast (lead): K4 +2 to +3.5, S8 0 to +1.5"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';D=json.load(open(P+'q179kd1G.json'));N=10881
for a,k in(('s8','l'),('k4','v')):
    R=[]
    for x in D['rows']:
        y=json.loads(json.dumps(x).replace('79kd1G',f'79k{a}G'));m=y['meta'];t=[[n,{k:e[k]}] for n,e in m['tab'] if k in e];p=len(x['prompt_ids']);assert t and p+N<=max(n for n,_ in m['tab'])+128
        y['n_end']=N;m.update(tab=t,M=400_000_000,last=p+N,by=f'step 336: only the {"KV" if k=="l" else "state"} cuts of q179kd1G, no memory limit',label='step336');R.append(y)
    json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R),open(P+f'q179k{a}G.json','x'));print(a,len(R),'cuts at',len(t),'moments')
