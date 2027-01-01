"""mk420.py CELL=BYTES .. [write] (host; step 420, round i42): EQUAL MEASURED PEAK ON THE REST OF THE TASK SET: arm O2 = the method Og solved at a cap BYTES a text lower (mk414b.py's solver and gates, unchanged), for KOR logic kp4 kp6 kp8 (step 409, .50, 208 items x 2 draws) and 16K v50 (200 items x 2 seeds)
BYTES, from the measured excess over PM-KVQ on @5 (steps 413, 414: 4K 1,128,000, 8K 1,224,000, both then at or under it): kp4 1,128,000; kp6 kp8 1,224,000; v50 1,400,000 (a guess by the trend; its own peak decides)
 CORRECTED 01:5x before any run: kp6 is the class of 16K texts (reach 23,097), so it is solved with the 16K figure 1,400,000, not 1,224,000
FROZEN 2027-01-02 02:0x before any output: O2 - H (PM-KVQ on @5; on KOR its row of step 409), right %, paired by item, 95 %: AHEAD AT EQUAL MEASURED PEAK in a cell = above 0 AND O2's own measured peak (k413.sh, same slots) <= H's; else open
 D1 (b) ON THE TASK SET at .50: maths, puzzles, KOR logic with equal weight (maths and puzzles over 4K O3, 8K O2, 16K O2; KOR over its three classes), item bootstrap: O2 - H above 0 at 95 % AND every cell's peak met; told with each task beside it, as reach, never as content. Against @4, @6, 8 bit beside at 98.75 %
Forecast (lead): KOR +1.5 [-3, 6] open; 16K +6; the set +5, above 0"""
import json,sys,numpy as np
AV,sys.argv=sys.argv,sys.argv[:1];import mk386 as E
K9,S,V,J=E.K9,E.S,E.V,E.J;FL=96+768*K9.c(2)+K9.WIN
for arg in [a for a in AV[1:] if a!='write']:
    c,dl=arg.split('=');dl=int(dl);memo={};T=[];bad=0
    for k in ([''] if c[0]=='k' else ['0','1']):
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R=[]
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                f=lambda M:J(E.follow(J(S.table(S.solve('Q',M,p,L,E.st,E.kv,E.m,0)[0],'Q')))[0]);t0=f(m['M']);assert E.norm(t0)==E.norm(m['tab']),('0 is not Og',y['rid']);M=m['M']-dl;t=f(M)
                w0=V.walk(t0,p,p+L,m['M'],False,False);w=V.walk(t,p,p+L,M,False,False);b=(M-FL)//589824;top=min(p+L,128*b+127);r=min(p+L,128*(max(w)//128)+127);assert r==top,('reach',y['rid'],r,top);memo[key]=t,M;T.append((min(p+L,128*(max(w0)//128)+127)-p,r-p,t[0][0]-p,t0[0][0]-p,np.mean([w[n][1]/w0[n][1] for n in w if n in w0]),M-max(v[0] for v in w.values())))
            z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O2');z['meta'].update(tab=memo[key][0],M=memo[key][1],arm='d79'+c+'O2',label='step420',by=f'step 420: the method solved at a cap {dl} B lower');R.append(z)
        if 'write' in AV: json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R),open(f'{K9.SP}/q179{c}O2{k}.json','x'))
    v=np.array(T);print(c,dl,len(memo),'tables: reach Og %.0f, O2 %.0f new tokens | first cut O2 %.0f, Og %.0f | state bytes O2 / Og %.3f | least room left %.0f B'%(*v[:,:5].mean(0),v[:,5].min()),flush=True)
