"""mk398b.py [write] (host): step 398, arm K5 (review 0101-0945, B1). F5 and P5 differ in when KV falls AND in which units fall and how deep: at token 5,580 F5 has 64 units at 2 bit, P5 none. K5 = F5's own ordered list of 352 one-width steps, in two lots at P5's two deadlines (first 176, then 176). State, code, widths at the end, reach, prompts, seeds as F5 and P5. A unit that passes two widths in one lot is coded twice, 4 > 3 > 2, as in F5 (eng322c.lower goes level by level)
FROZEN 2027-01-01 09:57, before any output of F5, G2 or K5; the room rule of mk398.py stands before it. right % of 720 lines, 95 %, texts resampled
 DELAY: F5 - K5 >= 1.9 above 0, and above 0 on lines both wrote = the same steps taken later keep content on this model. Upper end < 1.9 = timing is not it
 CHOICE: K5 - P5 by the same bars = which units and how deep, at P5's own deadlines
 mk398.py's CAUSE line (F5 - P5) is from now on the SUM of the two and is told so
Forecast (lead): F5 - K5 +1.5, K5 - P5 +1"""
import json,sys,numpy as np,sol322c as S
D=S.D+'E-0191/specs/';F,P=(json.load(open(D+f'an398_{a}.json')) for a in('F5','P5'));g=S.geo('tiiuae/Falcon-H1R-7B');memo={}
for x,y in zip(F['rows'],P['rows']):
    assert x['id']==y['id'] and x['seed']==y['seed'] and x['prompt_ids']==y['prompt_ids'] and x['cap']==y['cap'];f,p=x['plan'],y['plan'];k=json.dumps([f,p])
    if k not in memo:
        assert f['state']==p['state'] and f['kv']==p['kv'] and all(e[1]=='k' for e in f['ev']+p['ev']);d=[e[0] for e in p['ev']];assert d==sorted(d) and len(d)==len(f['ev'])==352
        q=dict(f,ev=[[t,*e[1:]] for t,e in zip(d,f['ev'])]);n=len(x['prompt_ids']);assert q['reach']==p['reach'];m=S.check(g,q,n,14336,x['cap']);assert m<=0,m
        w={tuple(e[:3]):e[3] for e in q['kv']}
        for e in q['ev']: assert w[tuple(e[2:5])]==e[5]+1;w[tuple(e[2:5])]=e[5]
        memo[k]=q;print('lots',{t:d.count(t) for t in sorted(set(d))},'at 2 bit after the first',sum(e[5]==2 for e in q['ev'][:176]),'V steps in it',sum(e[3]==1 for e in q['ev'][:176]),'reach',q['reach'],'largest bytes - cap %.0f'%m)
    x['plan']=memo[k]
print(len(F['rows']),'rows',len(memo),'plans')
if 'write' in sys.argv: json.dump(F,open(D+'an398_K5.json','x'))
