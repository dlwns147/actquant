"""mkC16.py: bd40cH_KK -> bd40cC_KK for N16 (C = H with an unreachable limit)"""
import mk140h as X,json,collections,glob,os
fs=sorted(glob.glob(X.R+'bd40cH_[0-9][0-9].json'));assert fs
for f in fs:
    d=json.load(open(f))
    for x in d['rows']: x['rid']=x['rid'].replace('_40cH','_40cC');x['meta'].update(arm='d40cC',M=1<<40)
    p=f.replace('cH_','cC_');assert not os.path.exists(p);json.dump(d,open(p,'w'));print(os.path.basename(p),len(d['rows']),dict(collections.Counter(x['meta']['task'] for x in d['rows'])),{x['rid'][-1] for x in d['rows']})
