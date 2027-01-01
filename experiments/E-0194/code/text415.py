"""text415.py (host, files only; step 415; i41 Codex): does the better of two falling schedules differ BY TEXT? Written before its output was seen.
Records of step 406: Og/Ov (joint queue), Ot/Ou (5-bit drop when memory first fills, then KV), Ol/Om; .50, 200 items x 4 draws, 4K and 8K. Right = graded, cut = wrong.
d_is = right(joint) - right(rule), item i, draw s; q = mean over items of mean over s != t of d_is d_it (unbiased for E delta^2); m = E delta.
Gain of a PERFECT choice by text over the better fixed schedule G = (E|delta| - |m|) / 2, (q - |m|) / 2 <= G <= (sqrt q - |m|) / 2. Held out: choose by three draws, judge on the fourth (ties half).
RULE (97.5 % a length, main pair Og - Ot): upper end of the upper bound < 3 points at both lengths = DEAD; held-out gain's or the lower bound's lower end > 3 = ROOM; else OPEN.
POWER beside it: the same numbers when d's draws are shuffled over items (no text effect at all): if the upper end is above 3 there too, OPEN says nothing for or against.
Draws must differ: share of items with equal token count in two draws of one arm. Forecast (lead): q about .01 to .02, OPEN, held-out gain below 1."""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
W={'joint':('Og','Ov'),'late5':('Ot','Ou'),'at5':('Ol','Om')}
def q_(d): s=d.sum(1);return (s*s-(d*d).sum(1))/12
def held(d): s=d.sum(1)[:,None]-d;return (np.sign(s)*d).mean(1)/2   # right of the pick minus the mean of both
def stats(d,I):
    x=q_(d);h=held(d);m=d.mean(1)
    M=m[I].mean(1);Q=x[I].mean(1);H=h[I].mean(1)
    f=lambda M,Q,H:(M,Q,(Q-abs(M))/2,(np.sqrt(np.maximum(Q,0))-abs(M))/2,H-abs(M)/2)
    P=f(m.mean(),x.mean(),h.mean());D=f(M,Q,H)
    return [(a,*np.percentile(b,(1.25,98.75))) for a,b in zip(P,D)]
def show(t,S): print('  ',t,' '.join('%s %.2f [%.2f, %.2f]'%(k,*(100*v for v in s)) for k,s in zip(('m','q x100','low','UP','held-out'),S)))
for c,n in(('r','4K'),('u','8K')):
    R={a:json.load(open(B+f'{c}50{a}.json'))['rows'] for w in W.values() for a in w};J=sorted({i[:-2] for i in R['Og']});T=np.array([R['Og'][j+'#1']['task'] for j in J])
    Y={k:np.array([[float(R[a][j+s]['right']) for a in w for s in('#1','#2')] for j in J]) for k,w in W.items()}
    L={k:np.array([[R[a][j+s]['n'] for a in w for s in('#1','#2')] for j in J]) for k,w in W.items()}
    print(n,'items',len(J),'tasks',dict(zip(*np.unique(T,return_counts=True))),'equal token counts in two draws',{k:round(float(np.mean([(l[:,a]==l[:,b]).mean() for a in range(4) for b in range(a)])),3) for k,l in L.items()})
    I=g.integers(len(J),size=(20000,len(J)))
    for a,b in(('joint','late5'),('joint','at5'),('late5','at5')):
        d=Y[a]-Y[b];print(' ',a,'-',b,'share of d not 0: %.3f'%(d!=0).mean());S=stats(d,I);show('all ',S)
        if (a,b)==('joint','late5'):
            print('   ->','ROOM' if max(S[2][1],S[4][1])>.03 else 'DEAD here' if S[3][2]<.03 else 'OPEN')
            e=d-np.array([d[T==t].mean() for t in T])[:,None];print('   q x100 after the task means are taken off: %.2f'%(100*q_(e).mean()))
            for t in np.unique(T):
                k=np.flatnonzero(T==t);show(t,stats(d[k],g.integers(len(k),size=(20000,len(k)))))
            Z=[];U=[]
            for _ in range(200):
                z=np.stack([d[g.permutation(len(J)),s] for s in range(4)],1);s=stats(z,I[:2000]);Z.append(s[3][2]);U.append(s[1][0])
            print('   NO TEXT EFFECT (shuffled): upper end of UP median %.2f, share below 3: %.2f; share of shuffles with q >= the measured: %.3f'%(100*np.median(Z),np.mean(np.array(Z)<.03),np.mean(np.array(U)>=S[1][0])))
