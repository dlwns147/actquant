import sys; sys.path.insert(0,'experiments/E-0167/code')
from p1 import *
import itertools
R='experiments/'; OUT=R+'E-0167/results/'; REF=6998368
S=np.load(OUT+'streams_cost.npz'); out={}
pl={}
for s in range(4):
    c=S[f's{s}'][:,:5]; Pp={'native':c,'lin':prices_from(c[:,2])['lin'],'quad':prices_from(c[:,2])['quad']}
    for k,v in Pp.items(): pl[(k,f's{s}')]=plan(ALPHA*v,REF)
cwp=np.load(R+'E-0157/results/data/cw_head.npz')['per_stream'].reshape(4,768,5)
for s in range(4): pl[('cw',f's{s}')]=plan(cwp[s],REF)
for k,p in pl.items(): np.save(f'{OUT}plans/stream_{k[0]}_{k[1]}_{REF}.npy',p.astype(np.int8))
res={}
for k in ['native','lin','quad','cw']:
    ch=[int((pl[(k,f'a{a}'.replace('a','s'))]!=pl[(k,f's{b}')]).sum()) for a,b in itertools.combinations(range(4),2)]
    res[f'between_streams_{k}']=dict(pairs=ch,mean=float(np.mean(ch)))
for s in range(4):
    res[f'stream{s}_native_vs_lin']=int((pl[('native',f's{s}')]!=pl[('lin',f's{s}')]).sum())
    res[f'stream{s}_native_vs_quad']=int((pl[('native',f's{s}')]!=pl[('quad',f's{s}')]).sum())
res['native_vs_lin_mean']=float(np.mean([res[f'stream{s}_native_vs_lin'] for s in range(4)]))
res['native_vs_quad_mean']=float(np.mean([res[f'stream{s}_native_vs_quad'] for s in range(4)]))
# vs the frozen calib152 plans
for k in ['native','lin','quad']:
    base=np.load(OUT+f'plans/{"native" if k=="native" else k}_{REF}.npy')
    res[f'stream_vs_calib152_{k}']=[int((pl[(k,f's{s}')]!=base).sum()) for s in range(4)]
# which heads are lin-changed in all 4 streams
sets=[set(np.where(pl[('native',f's{s}')]!=pl[('lin',f's{s}')])[0]) for s in range(4)]
res['lin_changed_all4']=len(set.intersection(*sets)); res['lin_changed_union']=len(set.union(*sets))
c152=set(np.where(np.load(OUT+f'plans/native_{REF}.npy')!=np.load(OUT+f'plans/lin_{REF}.npy'))[0])
res['lin_changed_calib152_in_all4streams']=len(c152&set.intersection(*sets)); res['lin_changed_calib152_n']=len(c152)
res['hist']={f'{k[0]}_{k[1]}':{int(w):int((p==w).sum()) for w in menu} for k,p in pl.items()}
json.dump(res,open(OUT+'p1_streams.json','w'),indent=1); print(json.dumps({k:v for k,v in res.items() if k!='hist'},indent=0))
