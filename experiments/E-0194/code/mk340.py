"""mk340.py kd1 (host; mk306r.py with this rid ending): the settled PM-KVQ rivals N, A, H, I on the 100 counter texts of step 318, .50, same seeds, caps and end as q179kd1X / G: the settled comparison our PRESENT method G (fill) has not had on counters. Published forms: state coded at every write.
FROZEN 12-31 14:3x before output: G - best of the four, right lines of 720 (a) all lines, (b) lines both wrote; lead told when the simultaneous interval over the four is above 0; write rule differs (question 4 to the user), so (b) is not credited to allocation alone: beside it uncut - rival against uncut - G"""
import json,sys,mk179 as K9,mk214 as Q
SP=Q.SP;J=lambda t:json.loads(json.dumps(t));rd=lambda n:json.load(open(SP+n+'.json'));H={k:v for k,v in rd('q179b50N0').items() if k!='rows'};P={a:Q.plan(B)[0] for a,B in Q.ARM.items()};W=json.load(open(Q.HERE+'/wid214.json'));assert all(W[f'G79g{Q.ARM[a]}']==P[a].tolist() for a in P)
for c in sys.argv[1:]:
    X=rd(f'q179{c}X');R=[]
    for x in X['rows']:
        r=J(x);m=r['meta'];M=m['M'];[m.pop(k,None) for k in('tab','by','price')];nb=int((M-K9.UB-K9.WIN-K9.T1)//(8*K9.PQ[2]));m.update(j='PMK',plan='U8',pmk=dict(fin=[2]*8,nb=nb),res='NONE',gate=1,arm=f'd79{c}N');assert r['rid'].endswith(f'_79{c}X') and r['sched']==[[1,['rsr']]];r['rid']=r['rid'][:-1]+'N';R.append(r)
    n=f'q179{c}N'
    with open(SP+n+'.json','x') as f: json.dump(dict(H,mf=X['mf'],rows=R),f)
    h=Q.holds(rd(n));print(n,len(R),'rows can hold',min(h),'to',max(h),'of',R[0]['n_end'])
    for a in Q.ARM: d=Q.arm(n,a,P[a]);Q.put(n.replace('N',a),d,SP);h=Q.holds(d);print(n.replace('N',a),'can hold',min(h),'to',max(h))
