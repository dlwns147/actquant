"""text428.py flags | read (step 428; partner p211; rule FROZEN 01-02 08:4x before its output): step 415's cross-draw test on KOR-Bench logic, .50, 208 items x 2 draws: does the better of two plans differ BY ITEM there, where finished texts are often wrong (139 of 358), unlike maths and puzzles?
flags (Slurm CPU job): stopped and length of every saved text, one line parsed at a time -> ../kor409_flags.json.   read (host, small files)
Plans: the method (Og) against PM-KVQ on 8 bit, @4, @5, @6 (NT AF HE IW): whole configurations, not orders alone. d = right(rival) - right(method), two readings: ALL (right = graded and ended) and CONTENT (0 unless both ended)
q = mean_i d_i1 d_i2 (unbiased for E delta^2); gain of a perfect choice by item over the better fixed plan lies in [(q - |m|)/2, (sqrt q - |m|)/2]. Held out: chosen on one draw, read on the other. 97.5 %, items resampled. Shuffled control: draw 2 permuted over items, 400 times.
Also pooled over the four rivals: mean q, one-sided share of shuffles at or above it (the same permutation for all four)
RULE (CONTENT): upper end of the upper bound < 3 for all four = score direction closed on KOR too; pooled q above the shuffles (share < .05) AND a held-out gain whose interval is above 0 for some rival = matched orders are tried on KOR; else OPEN
Draw 1 carries the seed that chose the items' classes, draw 2 is fresh (p200). FORECAST: OPEN, for want of power: with two draws the upper bound reaches 5 to 9 points even with no item effect"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/';K=('NT','AF','HE','IW')
if sys.argv[1]=='flags':
    import os;o={}
    for g in(*K,'Og','Oz'):
        for t in'468':
            a=next(a for a in(g if g in K else [g]) if os.path.exists(f'{SP}q179kp{t}{a}.json'));n=f'q179kp{t}{a}';M={r['rid']:r['meta'] for r in json.load(open(SP+n+'.json'))['rows']}
            for l in open(B+n+'.jsonl'): q=json.loads(l);m=M[q['rid']];o[f"{g}#{m['item']}#{m['draw']}"]=[bool(q['stopped']),len(q['gen']),t]
    assert len(o)==6*416;json.dump(o,open('../kor409_flags.json','x'));print('flags written',len(o));sys.exit()
F=json.load(open('../kor409_flags.json'));S={q['id']:q['value']>0 for q in json.load(open(B+'kor409_kp.score.json'))};I=sorted({k.split('#',1)[1].rsplit('#',1)[0] for k in F});n=len(I);g=np.random.default_rng(428);J=g.integers(n,size=(20000,n))
E={a:np.array([[F[f'{a}#{i}#{k}'][0] for k in(0,1)] for i in I]) for a in(*K,'Og','Oz')};R={a:E[a]&np.array([[S[f'{a}#{i}#{k}'] for k in(0,1)] for i in I]) for a in E}
print('right, ended',{a:(round(100*R[a].mean(),1),round(100*E[a].mean(),1)) for a in E},'finished mistakes of the method',int((E['Og']&~R['Og']).sum()),'of',int(E['Og'].sum()))
up=lambda m,q:(np.sqrt(np.maximum(q,0))-abs(m))/2
def held(d): return np.stack([np.sign(d[:,1])*d[:,0],np.sign(d[:,0])*d[:,1]],1).mean(1)/2
f=lambda x,b:'%.2f [%.2f, %.2f]'%(100*x,*(100*np.percentile(b,(1.25,98.75))));P=[g.permutation(n) for _ in range(400)]
for name in('ALL','CONTENT'):
    Q=[];Z=np.zeros(400);ok=[];hh=[];print(name)
    for a in K:
        d=R[a].astype(float)-R['Og'];d=d*(E[a]&E['Og']) if name=='CONTENT' else d;m=d.mean(1);x=d[:,0]*d[:,1];h=held(d);M,X=m[J].mean(1),x[J].mean(1);H=h[J].mean(1)-abs(M)/2;u=up(M,X)
        z=np.array([(d[:,0]*d[p,1]).mean() for p in P]);Z+=z/4;Q.append(x.mean());ok.append(np.percentile(u,98.75)<.03);hh.append(np.percentile(H,1.25)>0)
        print(f'  {a} - method: m {f(m.mean(),M)} | q x100 {f(x.mean(),X)} (shuffled mean {100*z.mean():.2f}, share at or above {np.mean(z>=x.mean()):.3f}) | perfect choice at most {f(up(m.mean(),x.mean()),u)} | held out {f(h.mean()-abs(m.mean())/2,H)} | d not 0: {np.mean(d!=0):.3f}')
    s=np.mean(Z>=np.mean(Q));print(f'  pooled q x100 {100*np.mean(Q):.2f}, shuffled {100*Z.mean():.2f}, share at or above {s:.3f}')
print('VERDICT (CONTENT)','CLOSED ON KOR TOO' if all(ok) else 'ITEM EFFECT: TRY MATCHED ORDERS' if s<.05 and any(hh) else 'OPEN')
