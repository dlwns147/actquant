"""read147.py [dry] (host; step 147, frozen 12-27 08:15 before any item was drawn): fresh items F4, right by 5,120 tokens (a text cut at the limit = wrong), items resampled (both seeds of an item together, 20,000 draws, as read144j.py).
JS - K at 95 %: CONFIRMED if the interval is above 0; NOT CONFIRMED if its upper end < +3; else OPEN. JK - K the same at 97.5 %. Told, no verdict: maths and puzzles apart, each seed, JK - JS, who ended, texts both ended.
Refuses unless every arm holds exactly F4.json x 2 seeds. dry: made-up results in a scratch folder, no real file is opened"""
import json,sys,os
import numpy as np
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';N=20000;A=('K','JS','JK');TK=('math','zebra')
def load(F,D):
    I={x['group']:x['task'] for x in F['items']};V={}
    for a in A:
        f=[D+f'pu_d47a{a}_{t}.jsonl' for t in TK];miss=[x for t,x in zip(TK,f) if not os.path.exists(x) and t in I.values()]
        if miss: raise SystemExit(f'NOT COMPLETE: {[os.path.basename(x) for x in miss]}')
        R=[(t,json.loads(l)) for t,x in zip(TK,f) if os.path.exists(x) for l in open(x)];V[a]={y['id']:(float(y['value']>0 and not y['hit_cap']),float(not y['hit_cap']),y['n_gen']) for _,y in R};assert len(R)==len(V[a]),a
        assert set(V[a])=={f'{g}#{s}' for g in I for s in(1,2)},(a,'is not F4 x 2 seeds');assert all(I[y['id'][:-2]]==t for t,y in R),a
    return I,V
def ci(d,a=5.):
    g=np.random.default_rng(0);return (d.mean(),*np.percentile(np.concatenate([d[g.integers(0,len(d),(2000,len(d)))].mean(1) for _ in range(N//2000)]),(a/2,100-a/2)))
verdict=lambda q:'CONFIRMED' if q[1]>0 else 'NOT CONFIRMED' if q[2]<3 else 'OPEN';S=lambda q:'%+.1f [%.1f, %.1f]'%tuple(q)
def read(F,D):
    I,V=load(F,D);G=sorted(I);M={a:np.array([[[V[a][f'{g}#{s}'][k]*(100 if k<2 else 1) for s in(1,2)] for g in G] for k in range(3)]) for a in A};T=np.array([I[g] for g in G]);out={}
    print(f"F4 {len(G)} items ({(T=='math').sum()} maths, {(T=='zebra').sum()} puzzles) x 2 seeds; items drawn by rule '{F['rule']}'"+(f", one kind was short: {F['short']}" if F.get('short') else ''))
    for a in A: print(a,*[f'{w}: right {M[a][0][m].mean():.1f} ended {M[a][1][m].mean():.1f} mean tokens {M[a][2][m].mean():.0f} |' for w,m in(('all',T!=''),('math',T=='math'),('zebra',T=='zebra')) if m.any()])
    for x,y,p in(('JS','K',5.),('JK','K',2.5),('JK','JS',5.)):
        d=M[x][0]-M[y][0];q=out[x+y]=ci(d.mean(1),p);b=(M[x][1]>0)&(M[y][1]>0)
        print(f'{x} - {y} at {100-p} %:',S(q),'' if y=='JS' else 'FROZEN '+verdict(q));print('   ',*[f'{w} {S(ci(d[T==w].mean(1),p))} |' for w in TK if (T==w).any()],f'seed 1 {S(ci(d[:,0],p))} | seed 2 {S(ci(d[:,1],p))} | ended {S(ci((M[x][1]-M[y][1]).mean(1),p))} | both ended {b.sum()}: right {M[x][0][b].sum()/100:.0f} / {M[y][0][b].sum()/100:.0f}, mean tokens {M[x][2][b].mean():.0f} / {M[y][2][b].mean():.0f}')
    return {k:verdict(v) for k,v in out.items() if k!='JKJS'}
def dry():
    import tempfile;r=np.random.default_rng(147);F=dict(rule='both',short=None,items=[dict(group=f'{t[0]}{i}',task=t) for t in TK for i in range(100)]);D=tempfile.mkdtemp(prefix='read147_')+'/'
    def put(a,p,cut=.1,drop=0):
        for t in TK: open(D+f'pu_d47a{a}_{t}.jsonl','w').writelines(json.dumps(dict(id=f'{t[0]}{i}#{s}',value=int(r.random()<p),hit_cap=bool(r.random()<cut),n_gen=int(r.integers(1500,5120))))+'\n' for i in range(100-drop*(t=='math')) for s in(1,2))
    def same(a,b,f):      # b = a with a share f of its wrong answers made right
        for t in TK: open(D+f'pu_d47a{b}_{t}.jsonl','w').writelines(json.dumps(dict(y,value=int(y['value'] or r.random()<f),hit_cap=y['hit_cap'] and r.random()>=f))+'\n' for y in map(json.loads,open(D+f'pu_d47a{a}_{t}.jsonl')))
    put('K',.6);same('K','JS',.5);same('K','JK',0);v=read(F,D);assert v==dict(JSK='CONFIRMED',JKK='NOT CONFIRMED'),v
    put('K',.6);put('JS',.6);put('JK',.2);v=read(F,D);assert v['JSK']=='OPEN' and v['JKK']=='NOT CONFIRMED',v
    k=ci(np.arange(200.)%7);assert abs(k[0]-np.mean(np.arange(200)%7))<1e-9 and k[1]<k[0]<k[2];w=ci(np.arange(200.)%7,2.5);assert w[1]<k[1] and w[2]>k[2]
    put('JK',.6,drop=1)
    try: read(F,D);raise SystemExit('DRY FAIL: a missing item was not seen')
    except AssertionError: pass
    os.remove(D+'pu_d47aJK_zebra.jsonl')
    try: read(F,D);raise RuntimeError('DRY FAIL: a missing file was not seen')
    except SystemExit as e: assert 'NOT COMPLETE' in str(e)
    print('DRY RUN PASS (made-up numbers): three verdicts, wider interval at 97.5 %, a missing item and a missing file refused |',D)
if __name__=='__main__': dry() if sys.argv[1:]==['dry'] else print(read(json.load(open(P+'panel147/F4.json')),P+'b/results/'))
