"""mk140r.py: arm R (HKr of joint140r.py: as H, but the least read x error block is lowered, not the oldest) through mk140h.py; same words (go | smoke | check | same | end | grade). Ledger and counts of blocks a width are H's at every token"""
import sys,json,mk140h as X
X.KIND.clear();X.KIND['R']='HKr';X.M.J['R']='HKr';X.M.J.pop('H',None)
def smoke():
    d=X.rd('s140H');q={x['rid'][0]:x for x in d['rows']};R=[]
    for i,(k,j) in enumerate((('1','HKr'),('1','HKs'),('2','HKr'),('3','HKr'),('0','HKr'),('1','HKr'))): x=q[k];R.append(dict(x,rid=f'{i}_{j}',meta=dict(x['meta'],j=j,arm='sR')))
    json.dump(dict(d,rows=R),open(X.R+'s140R.json','w'));print('s140R',len(R))
def same():
    G={r['rid'][0]:list(r['gen']) for r in X.K.K7.slim(X.E+'s140R.jsonl')};x=X.rd('s140R')['rows'][0];p=len(x['prompt_ids']);z=next(n-p for n,v in X.simH('R',p,p+1500,x['meta']['M']).items() if v[0][1]);bad=0
    for a,b,w in(('0','5',1500),('0','1',z),('0','4',z)): k=next((i for i,(u,v) in enumerate(zip(G[a],G[b])) if u!=v),min(len(G[a]),len(G[b])));ok=k>=w;bad|=not ok;print(f'rows {a} and {b}: the same {k} first tokens; must be {w}:','PASS' if ok else 'FAIL')
    sys.exit(bad)
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            d=X.rd(n)
            for x in d['rows']: x['meta']['j']='HKr'      # the smoke's HKs row has the same ledger
            try: X.check(dict(np.load(X.E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),d);print(n,'ledger and widths equal the formula at every token PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    if w=='grade': sys.argv=['grade140.py',v[0]];sys.modules['mk140']=X.M;exec(compile(open(X.L+'/grade140.py').read(),'grade140.py','exec'),dict(__name__='__main__'));sys.exit()
    dict(go=X.go,smoke=smoke,same=same,end=X.M.end)[w](*v)
