"""mk306r.py CLASS.. (host; classes kl4 kl8 kl6): the settled PM-KVQ rivals on KOR logic, same items, seeds, limits, caps as X (q179<c>X): N = PM-KVQ 4 > 3 > 2 on a plain 8-bit state + PW; A, H, I = the same on GGA+PW states of mean 4, 5, 6 bit (user 12-29 17:0x: in every new comparison), made by mk214.arm. Nothing added to any of them"""
import json,sys,mk179 as K9,mk214 as Q
SP=Q.SP;J=lambda t:json.loads(json.dumps(t));rd=lambda n:json.load(open(SP+n+'.json'));H={k:v for k,v in rd('q179b50N0').items() if k!='rows'};P={a:Q.plan(B)[0] for a,B in Q.ARM.items()};W=json.load(open(Q.HERE+'/wid214.json'));assert all(W[f'G79g{Q.ARM[a]}']==P[a].tolist() for a in P)
for c in sys.argv[1:]:
    X=rd(f'q179{c}X');R=[]
    for x in X['rows']:
        r=J(x);m=r['meta'];M=m['M'];[m.pop(k,None) for k in('tab','by','price')];nb=int((M-K9.UB-K9.WIN-K9.T1)//(8*K9.PQ[2]));m.update(j='PMK',plan='U8',pmk=dict(fin=[2]*8,nb=nb),res='NONE',gate=1,arm=f'd79{c}N');assert r['rid'].endswith('_306X') and r['sched']==[[1,['rsr']]];r['rid']=r['rid'][:-5]+f'_79{c}N';R.append(r)
    n=f'q179{c}N'
    with open(SP+n+'.json','x') as f: json.dump(dict(H,mf=X['mf'],rows=R),f)
    h=Q.holds(rd(n));print(n,len(R),'rows can hold',min(h),'to',max(h),'of',R[0]['n_end'])
    for a in Q.ARM: d=Q.arm(n,a,P[a]);Q.put(n.replace('N',a),d,SP);h=Q.holds(d);print(n.replace('N',a),'can hold',min(h),'to',max(h))
