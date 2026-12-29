"""read251.py (host): step 251 by mk251.py's rule. Texts of XE that ended inside the thinking: end rule result when side_q179c50XE.json is there, else counted wrong and the upper bound told"""
import json,os,numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_';J=lambda n:json.load(open(R+n+'.json'));g=lambda a:{k:(float(v['right']),v['task']) for k,v in J('q179c50'+a)['rows'].items()}
A={a:g(a) for a in('X','XW','N')};Y={k.split('|')[1]:float(v['right']) for k,v in J('246_yc50').items()};A['XR (labelled)']={k:(Y.get(k,v[0]),v[1]) for k,v in A['XW'].items()}
A['choice by prompt']={k:(A['XW'] if v[1]=='math' else A['X'])[k] for k,v in A['X'].items()};E={k.split('|')[1]:float(v['right']) for k,v in J('246_ec50').items()};b=g('XE') if os.path.exists(R+'q179c50XE.json') else {}
A['XE + rise']={k:(E.get(k,b.get(k,(0.,))[0]),v[1]) for k,v in A['X'].items()};print('end rule in' if b else 'end rule not in: up to +2.0')
I=sorted({k.split('#')[0] for k in A['X']});tk=np.array([A['X'][i+'#1'][1] for i in I]);M={a:np.array([(v[i+'#1'][0]+v[i+'#2'][0])*50 for i in I]) for a,v in A.items()};G=np.random.default_rng(251).integers(0,len(I),(10000,len(I)));x=M['XE + rise']
for a,v in M.items(): d=x-v;q=d[G].mean(1);print(f'{a:20} {v.mean():5.1f} | maths {v[tk=="math"].mean():5.1f} | puzzles {v[tk=="zebra"].mean():5.1f} | XE + rise minus it {d.mean():+.1f} [{np.percentile(q,2.5):.1f}, {np.percentile(q,97.5):.1f}]')
