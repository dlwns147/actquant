"""mk435.py [write] (host): step 435 (round i54, contribution 2, second hybrid): how much content does an EXACT recurrent state save inside THE METHOD on Falcon-H1R-7B, over published stochastic rounding of the coded state? Counters, .50 of 14,336 new tokens, the 100 texts of an403_G2s
 Gs1, Gs2  an403_G2s (the method: state cuts + KV cuts, state code rounded stochastically, once in 9 writes), eng403.py   Gx1, Gx2  the same KV cuts at the same tokens, same end of memory (reach 13,644), state kept in exact FP32, no state cuts, eng402.py xstate 1 (its bytes lie above the cap: a DIAGNOSTIC bound, no arm of a table)
 draw 1 = the seeds on file, draw 2 = + 5,000,000. All four at 60 slots on gs14 (L40S): the 80-slot G2s on file is beside only
Differs between Gx and Gs: the state's store and its cuts, nothing else; texts part from the first token on
FROZEN 2027-01-02 before output; right % of 720 lines, the two draws averaged inside a text, 100 texts resampled, 95 %, M = 1.9 lines of 100
 RETIRE  Gx - Gs upper end < 1.9: no state code of any kind is built for Falcon; with Qwen (steps 405, 432) contribution 2 has no room shown on two hybrids
 ROOM    Gx - Gs >= 1.9 and lower end > 0: the four arms that say WHEN the error is made (before or after narrowing) are built
 else OPEN: the size is told, no more texts of this contrast
 beside, no verdict: lines both wrote, by quarter, lines written, each draw
LIMITS exact is no bound on a code that helps by chance or forgets better; counters are our own diagnostic
Forecast (lead): +1.5, OPEN"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';B=json.load(open(D+'an403_G2s.json'));assert len(B['rows'])==100 and B['sr']==1
def rows(x,k):
    R=[]
    for r in B['rows']:
        r=dict(r,seed=r['seed']+5_000_000*k)
        if x: p=r['plan'];assert all(e[2]==8 for e in p['state']);r['plan']=dict(p,ev=[e for e in p['ev'] if e[1]=='k'])
        R.append(r)
    return R
H={k:v for k,v in B.items() if k not in('rows','sr','slots')}
for a,x,k in(('Gs1',0,0),('Gs2',0,1),('Gx1',1,0),('Gx2',1,1)):
    J=dict(H,slots=60,**({'xstate':1} if x else {'sr':1}),rows=rows(x,k));v=J['rows'][0];print(a,{q:z for q,z in J.items() if q!='rows'},'seed',v['seed'],'events',len(v['plan']['ev']),'reach',v['plan']['reach'])
    if 'write' in sys.argv: json.dump(J,open(D+f'an435_{a}.json','x'))
if 'write' in sys.argv: J=dict(H,slots=2,xstate=1,rows=[dict(r,max=2400) for r in rows(1,0)[:2]]);json.dump(J,open(D+'an435_smoke.json','x'))
