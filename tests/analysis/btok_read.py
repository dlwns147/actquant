import json,glob,os,numpy as np
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; A='save/awq_table/'
R={}
for f in glob.glob(A+'2611180700_benchtok/Qwen3-8B/shard*.jsonl'):
    for x in map(json.loads,open(f)): R[x['id']]=x['rows']
def sc(D,i,task):
    if task in ('qasper',):
        f=f'{D}/m_lb16k_a100/longbench_{i}/pred/{task}.jsonl'; return {x['_id']:float(x['score']) for x in map(json.loads,open(f))}
    f=f'{D}/m_helmet50_a100/helmet_{i}_len16384/{task}.jsonl'; o={}
    for x in map(json.loads,open(f)):
        s=float(x['score']); o[x['i']]=s/100 if s>1 else s
    return o
FPD=glob.glob(A+'*_Qwen3-8B_axis_impact')[0]; S0=A+f'2611030000_Qwen3-8B_{T}_p2sel_moo4_keep'; KN=A+f'2611101700_Qwen3-8B_{T}_finals'
def feats(r):
    j=np.array(r['jsd_t']); g=np.array(r['gap']); fl=np.where(g>1e-6)[0]
    return dict(mean=j.mean(), max=j.max(), first=j[0], g0=g[0], nflip=len(fl), firstflip=(fl[0] if len(fl) else 99), maxgap=g.max())
for b,si,ki in [('5.155',3,7),('5.762',6,13)]:
    print('== budget',b)
    for task in ['qasper','icl_trec_coarse','icl_banking77','msmarco_rerank_psg']:
        fp=sc(FPD,0,task); so=sc(S0,si,task); kn=sc(KN,ki,task)
        rs={str(r['key']):r for r in R['S0:'+b] if r['task']==task}; rk={str(r['key']):r for r in R['knap:'+b] if r['task']==task}
        grp={'ours breaks':[], 'knap breaks':[], 'both keep':[]}
        for k in rs:
            kk=k if task=='qasper' else int(k)
            if kk not in fp or kk not in so or kk not in kn: continue
            if fp[kk]<0.5: continue
            d=so[kk]-kn[kk]
            g='ours breaks' if d<-0.3 else 'knap breaks' if d>0.3 else ('both keep' if so[kk]>=0.5 else None)
            if g: grp[g].append((feats(rs[k]),feats(rk[k])))
        out=[]
        for g,v in grp.items():
            if not v: out.append(f'{g} n0'); continue
            f=lambda key,w: np.mean([x[w][key] for x in v])
            out.append(f"{g} n{len(v)}: JSDmean o/k {f('mean',0):.3f}/{f('mean',1):.3f} max {f('max',0):.2f}/{f('max',1):.2f} first-tok JSD {f('first',0):.3f}/{f('first',1):.3f} nflip {f('nflip',0):.1f}/{f('nflip',1):.1f} 1st-flip-pos {f('firstflip',0):.1f}/{f('firstflip',1):.1f}")
        print(' ',task); [print('    ',o) for o in out]
print('== qasper first-token: FP16 top-1 prob and first-token flip, all FP16-right items')
for b,si,ki in [('5.155',3,7),('5.762',6,13)]:
    fp=sc(FPD,0,'qasper'); so=sc(S0,si,'qasper'); kn=sc(KN,ki,'qasper')
    rs={r['key']:r for r in R['S0:'+b] if r['task']=='qasper'}; rk={r['key']:r for r in R['knap:'+b] if r['task']=='qasper'}
    for lo,hi in [(0,.5),(.5,.8),(.8,1.01)]:
        ks=[k for k in rs if k in fp and fp[k]>=0.5 and lo<=rs[k]['p1'][0]<hi and k in so and k in kn]
        fo=np.mean([rs[k]['gap'][0]>1e-6 for k in ks]); fk=np.mean([rk[k]['gap'][0]>1e-6 for k in ks])
        bo=np.mean([so[k]<fp[k]-.3 for k in ks]); bk=np.mean([kn[k]<fp[k]-.3 for k in ks])
        print(b,f'FP16 p1 [{lo},{hi}) n {len(ks):3d}: first-token flip ours {fo:.2f} knap {fk:.2f} | broke ours {bo:.2f} knap {bk:.2f} | 1st-tok JSD ours {np.mean([rs[k]["jsd_t"][0] for k in ks]):.3f} knap {np.mean([rk[k]["jsd_t"][0] for k in ks]):.3f}')
