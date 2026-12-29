"""mk290.py [d] (host): STEP 290 = the interleaved counters (step 269b: 100 texts, one prompt length, 420 required lines of about 7,000 tokens, graded by rule, no question of when to stop) at the settled cap .50 with the arms of step 289:
 q179t50WLH = arm L (X untouched to its end, then key rows)    q179t50WPH = arm P (early queue). X on file: q179t69XH, 63.3 % right, cut by full memory in all texts; PM-KVQ forms 44.7 to 52.2
FROZEN before output, grade269b's right % of the 420 lines, 100 texts, text bootstrap: an arm PAYS IN CONTENT if arm - X has its lower end > 0; L's lines before X's end must be X's (same text). Beside: right in the lines X still reaches (P only), new recall errors
WHY: at N4 'right' is 'ended'; here a kept row or a lost one shows as a wrong line, so the added length is worth its content or not"""
import json,sys,contextlib,io,numpy as np
_a=sys.argv;sys.argv=['x','a'];import mk289 as K;S=K.S;T=K.T;SP=K.SP
d=json.load(open(SP+'q179t69XH.json'));M=d['rows'][0]['meta']['M'];p=len(d['rows'][0]['prompt_ids']);tab=K.conv(d['rows'][0]['meta']['tab']);assert all(len(y['prompt_ids'])==p and y['meta']['M']==M for y in d['rows'])
for a in ('M' if 'M' in _a else 'LP'):
    if a=='M': E,e,e0=K.solve2(M,p,12288)
    elif a=='L': E,e,e0=T.solve(M,p,12288)
    else: E,e,_=K.Q.solve(M,p,12288,by=K.MIX,D=K.DN);e0=S.solve('Q',M,p,12288,K.Q.st,K.Q.kv,np.ones((768,5),bool),0)[1]
    t=K.table(E);print(a,'X ends',e0-p,'arm ends',e-p,'of 12288',len(t),'steps')
    if a in 'LM': assert [n for n,_ in t[:len(tab)]]==[n for n,_ in tab]
    R=[]
    for y in d['rows']: y=json.loads(json.dumps(y));y['rid']=y['rid'].replace('69XH','50W'+a+'H');y['meta'].update(tab=t,by='step 290, arm '+a,by285='mix',arm='d79t50W'+a);R.append(y)
    assert len({y['rid'] for y in R})==100 and all('50W' in y['rid'] for y in R)
    if 'd' not in _a: json.dump(dict(d,driver='joint285',by='mix',rows=R),open(SP+f'q179t50W{a}H.json','x'))
