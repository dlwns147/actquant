# late424.py (step 424, files only; review 0102-0345 D1, before any output): what releasing the state's write queue at the wall can win at .50. 7 of 8 waiting writes a head = 7 x 264 x 768 = 1,419,264 B = 308 tokens of 2-bit KV (589,824 B a block of 128).
# COUNT: texts of a reference (W4 alone; nothing lowered; the method at .60) that end RIGHT in (wall, wall + D], share of all texts, D = 128, 256, 308, 384; the same for D before the wall as a check on the rate. Equal weight a task (maths and puzzles over 4K, 8K, 16K; KOR over its texts).
# FROZEN: mean over the three tasks with D = 308 below 3 points in every reference, upper 95 % end included = the release cannot earn 3 points, closed; upper end above and mean below = not shown to have room; mean at 3 or more = worth a design, and question 5 (queue below 8 slots) is then needed from the user.
import sys,json,os,numpy as np
o=sys.stdout;sys.stdout=open('/dev/null','w');exec(open('split409.py').read());sys.stdout=o
g=np.random.default_rng(424);R=lambda f:json.load(open(B+f'results/side{f}.json'))['rows'];D=(-308,128,256,308,384);T={}
for name,fs in(('W4 alone','408_{c}'),('nothing lowered','_q179{c}50Oz'),('the method at .60','_q179{c}60Og')):
    P={}
    for t in('math','zebra'):
        L=[]
        for c in 'ruv':
            wl={int(k):v+128 for k,v in json.load(open(f'wall407_{c}50.json')).items()};r=R(fs.format(c=c));G=R(f'_q179{c}50Og');J=sorted({i[:-2] for i in r if i in G and G[i]['task']==t})
            L.append(np.array([[np.mean([bool(r[j+s]['right']) and (wl[G[j+s]['p']]<r[j+s]['n']<=wl[G[j+s]['p']]+d if d>0 else wl[G[j+s]['p']]+d<r[j+s]['n']<=wl[G[j+s]['p']]) for s in('#1','#2')]) for d in D] for j in J])*100)
        P[t]=L;print(f'{name:18s} {t:6s}',' | '.join(f'D {d}: '+' '.join(f'{l[:,i].mean():.1f}' for l in L) for i,d in enumerate(D)))
    e=np.mean([np.mean([l.mean(0) for l in L],0) for L in P.values()],0);b=np.array([np.mean([np.mean([l[g.integers(len(l),size=len(l))].mean(0) for l in L],0) for L in P.values()],0) for _ in range(4000)]);lo,hi=np.percentile(b,(2.5,97.5),0)
    print(f'{name:18s} maths + puzzles',' | '.join(f'D {d}: {e[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]' for i,d in enumerate(D)),flush=True);T[name]=e
