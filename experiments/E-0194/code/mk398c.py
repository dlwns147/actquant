"""mk398c.py [write] (host): step 398 c, owed 75 (SP) and 77 (L5), sent since the room (10.0) and the lead of G2 are shown. Falcon-H1R-7B, counters, .50, everything as mk398.py
 SP  G2's plan before its state heads are put in GGA+PW's order: heads by OUR stored-path price, same KV cuts, times and state bytes. SP - G2 = our head score against the published one IN ANSWERS on a hybrid where KL favours ours (.709 to .775, steps 331, 363)
 L5  F5's 352 KV steps at F5's own tokens, in PM-KVQ's plain order (layer by layer, all to 3 bit, then all to 2 bit) in place of ours. F5 - L5 = our KV price
FROZEN 2027-01-01 before output; right % of 720 lines, texts resampled, 95 %: SP - G2 >= 1.9 above 0, and above 0 on lines both wrote = our head score earns answers on this model; upper end < 1.9 = it does not. F5 - L5 by the same bars. Forecast (lead): SP - G2 +1, F5 - L5 +0.5"""
import json,sys,numpy as np;AV,sys.argv=sys.argv,sys.argv[:1];import mk398 as M
S=M.S;D=M.D+'E-0191/specs/';g,T=M.g,M.T;F,P,G=(json.load(open(D+f'an398_{a}.json')) for a in('F5','P5','G2'));mm={};R={'SP':[],'L5':[]}
cnt=lambda p:sorted(e[0] for e in p['ev'])
for x,y,z in zip(F['rows'],P['rows'],G['rows']):
    n=len(x['prompt_ids']);assert x['id']==y['id']==z['id'] and x['cap']==z['cap']
    if n not in mm:
        q=S.plan(g,M.QS,n,T,x['cap']);f,o=x['plan'],y['plan']['ev'];assert q['reach']==z['plan']['reach'] and [e for e in q['ev'] if e[1]=='k']==[tuple(e) if isinstance(q['ev'][0],tuple) else e for e in z['plan']['ev'] if e[1]=='k'],'KV cuts or reach of G2'
        assert len(o)==len(f['ev'])==352 and [e[5] for e in o]==[3]*176+[2]*176,'not PM-KVQ s plain order';l=dict(f,ev=[[e[0],*w[1:]] for e,w in zip(f['ev'],o)]);assert S.check(g,l,n,T,x['cap'])<=0 and S.check(g,q,n,T,x['cap'])<=0
        mm[n]={u:q[u] for u in('state','kv','ev','reach')},l
        a=lambda p:{(e[2],e[3]):e[4] for e in p['ev'] if e[1]=='s'};u,v=a(q),a(z['plan']);print('SP: heads with another last width than G2',sum(u.get(k,8)!=v.get(k,8) for k in set(u)|set(v)),'of 1056; L5 order of layers',list(dict.fromkeys(e[2] for e in l['ev']))[:6],'first',l['ev'][0][0])
    R['SP'].append(dict(z,plan=mm[n][0]));R['L5'].append(dict(x,plan=mm[n][1]))
for a,b in(('SP',G),('L5',F)):
    print(a,len(R[a]))
    if 'write' in AV: json.dump(dict(b,rows=R[a]),open(D+f'an398_{a}.json','x'))
