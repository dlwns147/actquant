"""merge323.py (host): rq323_h1r7_a50_{0,4} from their halves x and y (names and kl joined, one exact row; the two exact rows must be 0)"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/rq323_h1r7_a50_'
for i in(0,4):
    a,b=(np.load(B+f'{i}{s}.jsonl.kl.npz') for s in'xy');n=[json.loads(str(z['names'][0])) for z in(a,b)];assert n[0][0]==n[1][0]=='exact' and a['rids'][0]==b['rids'][0] and max(np.abs(z['kl'][0,0]).max() for z in(a,b))<1e-6
    np.savez(open(B+f'{i}.jsonl.kl.npz','xb'),kl=np.concatenate([a['kl'],b['kl'][:,1:]],1),rids=a['rids'],names=np.array([json.dumps(n[0]+n[1][1:])]))
