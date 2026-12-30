"""read318s.py (host): the measured split, rule in mk318s.py's docstring (written before any output): V / G, K / G of total KL from G's first cut to G's end, 20 texts, N4 and N8 .50"""
import pairsx as P
M,rc=P.load('q179c50V_fM','../info318s.json','_300g',parts=range(1,5),ext='.jsonl.sxe.npz');print('texts',len(rc),sorted(M));o={}
for c in('N4_50','N8_50'):
    for a in 'VK': o[a+c]=r=P.ratio(M,rc,a+c,'G'+c,0.,True,'G'+c);h=P.ratio(M,rc,a+c,'G'+c,.5,True,'G'+c);print(c,a+' / G %.3f [%.3f, %.3f] texts %d'%r[:4],'last half %.3f [%.3f, %.3f]'%h[:3])
    print(c,'V + K = %.3f of G'%(o['V'+c][0]+o['K'+c][0]))

import numpy as np,json
I=json.load(open('../info318s.json'))  # p160: uncut baseline in V, K and G; R = uncut 8 bit + PW encoded at every write bounds it from above
for c in('N4_50','N8_50'):
    n=d=0.
    for k in range(1,5):
        z=np.load(f'{P.D}q179c50V_fM{k}.jsonl.sxe.npz')
        for f in z.files:
            if '_300gR' in f: q=f.split('_300g')[0];x,t,e=M['G'+c][q];e=min(e,rc[q]);n+=z[f][t:e,2].sum();d+=x[t:e].sum()
    print(c,'uncut row R / G %.3f = most that V / G and K / G each owe to the uncut state'%(n/d))
print('(p160: no next method from this alone) KV timing / choice next' if all(o['K'+c][0]>=.7 for c in('N4_50','N8_50')) else 'not KV alone','|','state format stays a lever' if any(o['V'+c][0]>=.4 for c in('N4_50','N8_50')) else 'state format no lever by this split')
