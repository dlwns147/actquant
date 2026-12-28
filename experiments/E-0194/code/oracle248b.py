"""oracle248b.py CELL.. (host): stronger form: XW for maths, XF3 for puzzles (chosen by the prompt's requested format, before any token) against XR; items bootstrap"""
import json,sys,os,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';side=lambda n:{k:(float(v['right']),v['task']) for k,v in json.load(open(R+f'side_{n}.json'))['rows'].items()}
for c in sys.argv[1:]:
    X=side(f'q179{c}XF3');W=side(f'q179{c}XW');C={k:(W[k] if W[k][1]=='math' else X[k])[0] for k in W};print(c,'chosen by prompt',sum(C.values()),'of',len(C),end=' ')
    f=R+f'side_246_y{c}.json'
    if os.path.exists(f):
        Y={k.split('|')[1]:v['right'] for k,v in json.load(open(f)).items()};Q={k:float(Y.get(k,W[k][0])) for k in W};I=sorted({k.split('#')[0] for k in W});d=np.array([sum(Q[i+s]-C[i+s] for s in('#1','#2'))/2 for i in I])*100;b=d[np.random.default_rng(248).integers(0,len(I),(10000,len(I)))].mean(1);print('XR',sum(Q.values()),'XR - chosen %+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(b,[2.5,97.5])),end='')
    print()
