# own audit of the specs on file: row = the JK / K8 row but for plan and table; ledger by the solver's count at every token
import json,glob,sys
A=(sys.argv+['G'])[1]      # arm letter
sys.path.insert(0,'/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code')
import solve164 as S4,refit164 as RF
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';w=RF.load()['width'].astype(int);mm={}
for c,ref,m in(('a','bd44aJK',50),('b','bd49bJA',50),('c','bd44cJK',25)):
    n=0;top=-1e9;low=1e9
    for f in sorted(glob.glob(R+f'bd64{c}{A}_[0-9][0-9].json')):
        i=f[-7:-5];X=json.load(open(f));Y=json.load(open(R+f'{ref}_{i}.json'));Z=json.load(open(R+f'bd68{c}K8_{i}.json'));assert X['plan2']=='A2' and len(X['rows'])==len(Y['rows'])==len(Z['rows'])==m
        for x,y,z in zip(X['rows'],Y['rows'],Z['rows']):
            assert all(x[k]==y[k] for k in x if k not in('rid','meta')) and all(x[k]==z[k] for k in('prompt_ids','seed','group')) and x['meta']['M']==y['meta']['M']==z['meta']['M_real'];p=len(x['prompt_ids']);k=(c,p,x['meta']['M'],json.dumps(x['meta']['tab']))
            if k not in mm: b,q=S4.walk(x['meta']['tab'],p,p+x['n_end'],w);mm[k]=(b.max()-x['meta']['M'],(q==2).all())
            top=max(top,mm[k][0]);n+=1
    assert n==400 and top<=0;print(c,n,'rows = the rows of',ref,'and K8 (items, seeds, order, caps); bytes by a second count at every token: largest minus cap',int(top),'PASS',flush=True)
P=lambda n:[x['rid'] for x in json.load(open(R+n+'.json'))['rows']]
for c in 'abc':
    q=[P(f'q64{c}{A}{k}') for k in(0,1)];a=[r for f in sorted(glob.glob(R+f'bd64{c}{A}_[0-9][0-9].json')) for r in P(f.split('/')[-1][:-5])];assert sorted(q[0]+q[1])==sorted(a) and len(q[0])==len(q[1])==200;d=json.load(open(R+f'q64{c}{A}0.json'));print(c,'queues: every row once;',{k:d.get(k) for k in('driver','mf','store','plan','cmp','plan2','cmp2')})
assert A!='G' or P('q64cGp0')==P('q64cG0');print('AUDIT PASS')
