"""mk390.py [write] (host): step 390 (p187): DOES OUR EXCHANGE RATE KEEP CONTENT, or does it only end more texts? Arms Oq (KV price x .25) and Oh (x 4) of step 386 on step 388's 100 counter texts, .50: q179kr1O{q,h}; Og = q179kr1Og. Same state heads (GGA+PW's order), code, cap, reach
FROZEN 01-01 05:4x before any of Og, Oq, Oh there was read: right % of 720 lines, and of the lines both wrote; texts resampled. Og above BOTH by >= 1.9 with the 95 % interval above 0 on all lines, and above 0 on lines both wrote = the rate keeps content: a general lever. Flat (both upper ends < 1.9) = its gain on the main tasks is told as finishing, not as allocation quality. One rescaled arm above Og by the same rule = a trade between tasks. Else open
On file (step 308, state written by fill, our head order): x .25 +.6, x 4 -.7 lines against the centre. Forecast (lead): within 1.9 of each other"""
import json,sys,numpy as np,mk386 as X,sched179 as S,mk179 as K9,verify179 as V
D=json.load(open(f'{K9.SP}/q179kr1Op.json'));memo={};R={'q':[],'h':[]};J=X.J
for y in D['rows']:
    u=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];q=(p,L,u['M'])
    if q not in memo:
        t=J(S.table(S.solve('Q',u['M'],p,L,X.st,X.kv,X.m,0)[0],'Q'));assert X.norm(t)==X.norm(u['tab']),('factor 1 is not Op',len(t),len(u['tab']));a=V.walk(t,p,p+L,u['M'],False,False);memo[q]={}
        for n,f in(('q',.25),('h',4.)):
            z,_=X.follow(J(S.table(S.solve('Q',u['M'],p,L,X.st,X.kv*f,X.m,0)[0],'Q')));w=V.walk(z,p,p+L,u['M'],False,False);assert max(w)==max(a);memo[q][n]=z;print(n,'reach',max(w)-p,'state bytes / Op second half %.3f'%np.mean([w[i][1]/a[i][1] for i in a if i>p+(max(a)-p)/2]))
    for n in 'qh': z=J(y);z['rid']=z['rid'].replace('79kr1Op','79kr1O'+n);assert z['rid']!=y['rid'];z['meta'].update(tab=memo[q][n],arm='d79kr1O'+n,label='step390');R[n].append(z)
for n in 'qh':
    if 'write' in sys.argv: json.dump(dict({a:v for a,v in D.items() if a!='rows'},rows=R[n]),open(f'{K9.SP}/q179kr1O{n}.json','x'))
