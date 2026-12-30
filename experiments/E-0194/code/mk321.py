"""mk321.py (host; step 321): the settled STATIC baselines on KOR logic (owed for the proposed main table, D1 (a)): T = GGA+PW + fixed KV split (arm G of step 179; the letter G is taken on KOR by the fill candidate), S = 2611.38968 on our width menu + PW. Same items, seeds, limits, caps as X (q179kl?X .50, q179km?X .60). Plans = those of the same length class and cap in step 179 (G79<class><cap>, G79<class>60s); at .50, and at .60 for 16K, S is the same plan as T, so not run again.
READING: right of all / ended / right among texts both ended, X - T paired by item, bootstrap 95 %, as read310.py; no word, told as measured (static rows end by full memory)"""
import json,mk179 as K9
SP=K9.SP+'/';J=lambda t:json.loads(json.dumps(t));rd=lambda n:json.load(open(SP+n+'.json'))
for k,c in(('4','a'),('8','b'),('6','c')):
    for r,z in(('50','kl'),('60','km')):
        for a in 'TS':
            if a=='S' and (r=='50' or c=='c'): continue
            B=rd(f'q179{c}{r}{"G" if a=="T" else "S"}0');m0=B['rows'][0]['meta'];X=rd(f'q179{z}{k}X');R=[];n=f'q179{z}{k}{a}'
            assert {(x['meta']['plan'],x['meta']['kvw'],x['meta']['state']) for x in B['rows']}=={(m0['plan'],m0['kvw'],m0['state'])}
            for x in X['rows']:
                q=J(x);m=q['meta'];M=m['M'];[m.pop(y,None) for y in('tab','by','price')];m.update(j='SPs',plan=m0['plan'],kvw=m0['kvw'],state=m0['state'],res='NONE',gate=1,arm='d79'+n[4:],label='step321');q['rid']=q['rid'].rsplit('_',1)[0]+'_79'+n[4:];assert m['M']==M and q['sched']==B['rows'][0]['sched'] and set(q)==set(B['rows'][0]),set(q)^set(B['rows'][0]);R.append(q)
            h=[(max(K9.walk(q,len(q['prompt_ids'])+q['n_end']))-len(q['prompt_ids']))/q['n_end'] for q in R];print(n,len(R),m0['plan'],'KV',m0['kvw'],'state bytes',m0['state'],'holds / limit %.3f to %.3f'%(min(h),max(h)))
            json.dump(dict({y:v for y,v in B.items() if y!='rows'},mf=X['mf'],rows=R),open(SP+n+'.json','x'))
