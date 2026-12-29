"""mk269c.py (host): step 269c (user 12-29 17:0x): PM-KVQ 4 > 3 > 2 on a FIXED GGA+PW state of mean 4 | 5 | 6 bit (arms A, H, I of step 214, same plans wid214.json) on the counters at the settled caps .50 (H) and .60 (K); from arm N's specs of step 269b exactly as mk214.arm does"""
import json,os,ledger214 as L,mk214 as Q
SP=Q.SP;W=json.load(open(Q.HERE+'/wid214.json'))
for c in 'HK':
    for a,B in Q.ARM.items():
        d=json.load(open(SP+f'q179t69N{c}.json'));S=Q.by(W[f'G79g{B}']);G=f'G79g{B}';assert (d['driver'],d['plan'],d['cmp'],d['codec'],d['kvsign'],d['ledger_state'],d['real'])==('joint184','U8','NONE','nearest',1,L.UB,L.UB);d.update(driver='joint214',plan=G,pb=S,ledger_state=S,real=S)
        for r in d['rows']:
            m=r['meta'];assert (m['j'],m['plan'],m['res'],m['gate'])==('PMK','U8','NONE',1) and 'state' not in m;nb=L.nbp(m['M'],S);assert nb>=m['pmk']['nb'];r['rid']=r['rid'].replace('_79t69N'+c,f'_79t69{a}{c}');m.update(arm=f'd79t69{a}{c}',plan=G,state=S,pmk=dict(m['pmk'],nb=nb))
        f=SP+f'q179t69{a}{c}.json';assert not os.path.exists(f);json.dump(d,open(f,'w'));print(a+c,'mean',B,'bit, state',S,'B, blocks',nb,'holds',sorted(set(Q.holds(d))),'new tokens')
