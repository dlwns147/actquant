"""room368c.py (host): room368.py's count for the counter rows (steps 355, 369, 370): could PM-KVQ's integer program end a layer above 2 bit, or its arenas differ, in arms N A H I of q179kr1* (.50) and q179kr6* (.60)?"""
import json,room368 as R
for c,t in(('1','.50'),('6','.60')):
    for a in 'NAHI':
        X=json.load(open(f'{R.SP}q179kr{c}{a}.json'))['rows'];q=[R.room(x,R.ST[a]) for x in X];ok=all(x['meta']['pmk']==dict(fin=[2]*8,nb=z[4]) for x,z in zip(X,q));e='widths' if max(z[2] for z in q)>0 else 'arena only' if any(z[4]>z[1]>0 and z[2]>=0 for z in q) else 'no change'
        print(t,a,'layers with room at 3 bit',sorted({z[2] for z in q}),'at 4 bit',sorted({z[3] for z in q}),'nb - Q',min(z[4]-z[1] for z in q),max(z[4]-z[1] for z in q),'spec as read' if ok else 'SPEC NOT AS READ','->',e)
