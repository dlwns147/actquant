"""mkst.py: step 15 specs. sd_I (dump: text read to t by the deployed codec), sr_I (rule run: exact reading to t, load W5S / HX1017 state, encode, go on) for I = 0..2 (<= 100 texts each); same files for both engines.
Smoke: sdx (4 texts, exact reading, dump at 64), srx (same texts: no action / load own exact state, no encoding; must give identical text; third copy: load + encode + rsr runs)"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'; T=6144; R=[]
for k in (0,1):
    for x in map(json.loads,open(D+f'E-0190/out/d/W5S_{k}.jsonl')):
        if x['meta']['task']=='math' and 248069 not in x['gen'][:T] and len(x['gen'])>T: R.append((k,x))
print('texts',len(R)); w=lambda n,r:json.dump(dict(rows=r),open(D+f'E-0191/specs/{n}.json','w'))
def row(k,x,t,sched,n_end,arm,after='free'):
    key=f"{x['group']}_k{k}"; return dict(rid=f'{key}_{arm}',group=x['group'],prompt_ids=x['prompt_ids'],hist=x['gen'][:t+1],kind='Q',t_b=t,actions=[],sched=sched,after=after,seed=int(x['seed'])+1000003*51,n_end=n_end,klref=None,arm=None,probe=0,meta={**x['meta'],'arm':arm,'k':k,'t':t,'key':key})
R.sort(key=lambda z:(z[1]['group'],z[0]))
for i in range(3):
    c=R[i::3]; w(f'sd_{i}',[row(k,x,T,[[1,['rsr']],[T,['dump']]],T+1,'dump') for k,x in c]); w(f'sr_{i}',[row(k,x,T,[[1,['stopq']],[T,[f'load:{s}','encode']],[T,['rsr']]],16384,'S'+s) for k,x in c for s in ('W5S','HX1017')]); print(i,len(c))
s=R[::70][:4]; w('sdx',[{**row(k,x,64,[[1,['stopq']],[64,['dump']]],65,'dump'),'rid':f'{i}'} for i,(k,x) in enumerate([z for z in s for _ in range(4)])])   # same batch (16 rows, same order) as srx: only then can the text be bit-equal
w('srx',[row(k,x,64,sc,400,a) for k,x in s for a,sc in (('none',[[1,['stopq']]]),('own',[[1,['stopq']],[64,['load:X']]]),('enc',[[1,['stopq']],[64,['load:X','encode']],[64,['rsr']]]),('old',[[1,['stopq']],[64,['load:X','reencode']],[64,['rsr']]]))])
