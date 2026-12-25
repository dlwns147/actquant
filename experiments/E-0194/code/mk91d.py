"""mk91d.py E | D0r D0c H0r H0c: step 91's deadline arms (= mk87.py). Texts of the exact state (EE, on file) or of a mean-law arm (rows graded with the end rule) still thinking at 7,392 -> </think> + opened answer -> specs/d91_{E|ARM}_{i}.json. Container"""
import json,sys
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/mk87.py').read();exec(s[s.index('import json'):s.index('A=dict(')])
for a in sys.argv[1:]:
    src=rows('EE',B+'E-0187/results/') if a=='E' else rows(a,E);J=dict(json.load(open(R+f'b{a}_00.json'))) if a!='E' else {};J.pop('rows',None);o=[]
    for k,r in sorted(src.items()):
        g=r['gen_ids']
        if len(g)<=T0 or TE in g[:T0]: continue
        x=json.loads(json.dumps(SP[k]));z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=k+'@'+a,seed=r['seed'],hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free',actions=[],sched=json.load(open(R+'t87x_0.json'))['rows'][0]['sched'] if a=='E' else [[1,['rsr']],[2,['stopq@'+','.join(map(str,range(24)))]]]);x['meta'].update(t0=T0,arm85=a,res=None,gate=1);o.append(x)
    if a=='E': J=dict(plan=json.load(open(R+'t87x_0.json'))['plan'])
    N=-(-len(o)//100);[json.dump(dict(J,rows=o[i::N]),open(R+f'd91_{a}_{i}.json','w')) for i in range(N)];print(a,'forced',len(o),'in',N)
