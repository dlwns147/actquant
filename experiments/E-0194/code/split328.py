"""split328.py split|merge (host): rq328_h1r7_a50_{0,4} (counters, long prompts: 11 arms do not fit 48 GB) as halves x, y, one exact row each, and back"""
import json,sys,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';n=lambda t:f'rq328_h1r7_a50_{t}'
for t in('0','4'):
    if sys.argv[1]=='split':
        J=json.load(open(R+f'E-0191/specs/{n(t)}.json'));A=J['arms'];k=(len(A)-1+1)//2
        for h,a in(('x',A[1:1+k]),('y',A[1+k:])): json.dump(dict(J,arms=[A[0]]+a),open(R+f'E-0191/specs/{n(t+h)}.json','x'));print(t+h,[q['name'] for q in a])
    else:
        Z=[np.load(R+f'E-0194/b/{n(t+h)}.jsonl.kl.npz') for h in 'xy'];N=[json.loads(str(z['names'][0])) for z in Z];K=[z['kl'][0] for z in Z];assert N[0][0]==N[1][0]=='exact' and max(abs(k[0]).max() for k in K)<1e-6
        np.savez_compressed(open(R+f'E-0194/b/{n(t)}.jsonl.kl.npz','xb'),kl=np.concatenate([K[0],K[1][1:]])[None],rids=Z[0]['rids'],names=np.array([json.dumps(N[0]+N[1][1:])]));print('merged',t,N[0]+N[1][1:])
