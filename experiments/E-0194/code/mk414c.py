"""mk414c.py = mk414b.py, arm O3 (p205: O2's own peak at 4K stood .016 GiB above @5; BYTES = 956,000 + 172,000)
mk414b.py CELL=BYTES .. [write] (host): step 414 again, p204: mk414.py's O1 was NOT Og at a lower cap (it replayed Og's finished list: 128 attainable tokens lost, heads inside an event in id order, state / KV interleaving made up). Arm O2 = the method Og itself solved at the cap M - BYTES: mk386.py's solver (factor 1), then mk383.follow (GGA+PW's head order)
BYTES = what the method held MORE than PM-KVQ on GGA+PW @5 (H) a text in the measured torch peak of step 413 (cuts one by one, 100 slots)
GATE  at 0 bytes table = Og's own on file in every row; at the lower cap a row reaches its target or the last token that fits with every unit at 2 bit
FROZEN 2027-01-01 23:4x before any output of O2 (and with none of O1 read): as mk414.py: O2 - H, right % over 200 items x 2 seeds a cell, paired by item, 95 %, each cell and both with equal weight: AHEAD AT EQUAL MEASURED PEAK = above 0 AND O2's own measured peak <= H's; else open. Told as reach, never as content; H at .50 = the project's fallback, the program has no solution there"""
import json,sys,numpy as np
AV,sys.argv=sys.argv,sys.argv[:1];import mk386 as E
K9,S,V,J=E.K9,E.S,E.V,E.J;FL=96+768*K9.c(2)+K9.WIN
for arg in [a for a in AV[1:] if a!='write']:
    c,dl=arg.split('=');dl=int(dl);memo={};T=[]
    for k in '01':
        D=json.load(open(f'{K9.SP}/q179{c}Og{k}.json'));R=[]
        for y in D['rows']:
            m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];key=(p,L,m['M'])
            if key not in memo:
                f=lambda M:J(E.follow(J(S.table(S.solve('Q',M,p,L,E.st,E.kv,E.m,0)[0],'Q')))[0]);t0=f(m['M']);assert E.norm(t0)==E.norm(m['tab']),('0 is not Og',y['rid']);M=m['M']-dl;t=f(M)
                w0=V.walk(t0,p,p+L,m['M'],False,False);w=V.walk(t,p,p+L,M,False,False);b=(M-FL)//589824;top=min(p+L,128*b+127);r=min(p+L,128*(max(w)//128)+127);assert r==top,('reach',y['rid'],r,top);memo[key]=t,M;T.append((min(p+L,128*(max(w0)//128)+127)-p,r-p,t[0][0]-p,t0[0][0]-p,np.mean([w[n][1]/w0[n][1] for n in w if n in w0]),M+0-max(v[0] for v in w.values())))
            z=J(y);assert z['rid'].count('79'+c+'Og')==1;z['rid']=z['rid'].replace('79'+c+'Og','79'+c+'O3');z['meta'].update(tab=memo[key][0],M=memo[key][1],arm='d79'+c+'O3',label='step414c',by=f'step 414b: the method solved at a cap {dl} B lower (measured peak = PM-KVQ on @5)');R.append(z)
        if 'write' in AV: json.dump(dict({q:v for q,v in D.items() if q!='rows'},rows=R),open(f'{K9.SP}/q179{c}O3{k}.json','x'))
    v=np.array(T);print(c,dl,len(memo),'tables: reach Og %.0f, O2 %.0f new tokens | first cut O2 %.0f, Og %.0f | state bytes O2 / Og %.3f | least room left %.0f B'%(*v[:,:5].mean(0),v[:,5].min()),flush=True)
