# Price map at 32K: J at 32K (route-mode J, PG19) vs HELMET 32K macro, same 40 configs per model, within-budget pairs (exploratory diagnosis)
import json,glob,sys,numpy as np
exec(open('tests/analysis/h32map.py').read().split("for m,KN,kf in")[0])
def rd(pat):
    o={}
    for f in glob.glob(pat):
        for x in map(json.loads,open(f)): o[x['id']]=x
    return o
for m,KN,kf in [('Qwen3-8B',f'2611101700_Qwen3-8B_{T}_finals',lambda i:2*i+1),('Llama-3.1-8B-Instruct',f'2610150100_Llama-3.1-8B-Instruct_{T}_mckpfp16keep',lambda i:i)]:
    R=rd(f'save/awq_table/2611201330_plen2/{m}/L32768/shard*.jsonl')|rd(f'save/awq_table/2611201500_plen3/{m}/L32768/shard*.jsonl')
    def E(x):
        nl=len(x['LG'][0]); a=b=0.0
        for d in x['LG']:
            for l in range(0,2*nl//3):
                if d[l] is None: continue
                s=np.array(d[l]); a+=s[7].sum(); b+=s[8].sum()
        return a/max(b,1e-9)
    OD=f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep'; KD=f'save/awq_table/{KN}'; PD=glob.glob(f'save/awq_table/2611130100_{m}_{T}_top5')[0]
    S0=list(csv.DictReader(open(OD+'/archs.csv'))); K=list(csv.DictReader(open(KD+'/archs.csv'))); P5=list(csv.DictReader(open(PD+'/archs.csv')))
    C=[]
    for i in range(10):
        b=S0[i]['budget']; cs=[(OD,i,S0[i]['arch_json'],f'S0:{b}'),(KD,kf(i),K[kf(i)]['arch_json'],f'knap:{b}')]+[(PD,int(r['idx']),r['arch_json'],'top5:'+r['who']) for r in P5 if r['budget']==b and r['who'].split(':')[1] in('ours','knap') and r['who'].endswith(':2')]
        for D,ix,aj,rid in cs:
            if rid not in R: continue
            X=load(D,ix,32768)
            if len(X)==10: C.append(dict(b=b,x=feats(json.loads(aj)),X=X,J=-np.log(np.mean(R[rid]['J'])),E=-E(R[rid])))
    P=[]
    for b in sorted({c['b'] for c in C},key=float):
        cs=[c for c in C if c['b']==b]
        for i in range(len(cs)):
            for k in range(i+1,len(cs)):
                d=fam(cs[i]['X'],cs[k]['X'])
                if d: P.append((b,cs[i]['x']-cs[k]['x'],np.mean(list(d.values())),cs[i]['J']-cs[k]['J'],cs[i]['E']-cs[k]['E']))
    DX=np.array([p[1] for p in P]); sd=DX.std(0)+1e-9
    fit=lambda y: np.linalg.solve((DX/sd).T@(DX/sd)+10*np.eye(len(FN)),(DX/sd).T@y)
    W={n:fit(np.array([p[j] for p in P])) for n,j in (('HELMET32K',2),('J32K',3),('E32K',4))}
    cos=lambda a,b:a@b/np.linalg.norm(a)/np.linalg.norm(b)
    print(f'== {m}: {len(C)} configs, {len(P)} pairs; standardized price, normalized (+ = more bits better)')
    print(f"{'':10s}"+' '.join(f'{n:>7s}' for n in FN))
    for n,w in W.items(): print(f'{n:10s}'+' '.join(f'{v:+7.2f}' for v in w/np.abs(w).max())+(f'   cos with HELMET {cos(w,W["HELMET32K"]):+.2f}' if n!='HELMET32K' else ''))
