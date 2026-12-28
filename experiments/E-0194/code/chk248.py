import sys;sys.path.insert(0,'.')
import numpy as np,json,os,sched179 as S
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W0=np.array([int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']]);half=np.load(D+'E-0194/feat217.npz')['half']
w=np.array([S.W[i] for i in S.IA]);print('A2 widths (arm Z, from the start)',{b:int((w==b).sum()) for b in S.W},'| of the 162',{b:int((w[W0]==b).sum()) for b in S.W},'| its 2-bit heads fast',int(((w==2)&(half<32)).sum()))
R=D+'E-0194/b/results/side_'
for c in('a50','b50','c50','a60','b60','c60'):
    for a in('X','Z','XW'):
        f=R+f'q179{c}{a}.json'
        if os.path.exists(f):
            v=list(json.load(open(f))['rows'].values());o=[]
            for t in('math','zebra'):
                q=[x for x in v if x['task']==t];e=[x['n'] for x in q if x['stopped']];o.append(f"{t} right {100*np.mean([x['right'] for x in q]):.1f} ended {100*len(e)/len(q):.1f} median len (all) {int(np.median([x['n'] for x in q]))}")
            print(c,a,' | '.join(o))
