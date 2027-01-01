"""split409.py (host; round i40, Claude's free test): KOR logic .50, step 409's saved texts: a text counts as ended only if it ends inside the METHOD's own memory wall for its prompt (wall409_kp*.json + 128, p199), so reach is the same in every arm
FROZEN 2027-01-01 20:2x before it was run: nothing lowered - method, ended (and right) inside the wall: upper end < 3 = no room inside the setting on KOR either; >= 3 with the interval above 0 = the cuts lengthen texts; else OPEN. Item bootstrap, 95 %"""
import sys,json,numpy as np
sys.argv=['x','none'];src=open('read409.py').read();exec(src[:src.index("if sys.argv[1]=='rows'")])
W={t:{int(k):v+128 for k,v in json.load(open(f'wall409_kp{t}.json')).items()} for t in '468'}
P={(r['meta']['item']):(len(r['prompt_ids']),t) for t in '468' for r in json.load(open(f'{SP}q179kp{t}Og.json'))['rows']}
Q={q['id']:q['value']>0 for q in json.load(open(B+'kor409_kp.score.json'))};Q4={q['id']:q['value']>0 for q in json.load(open(B+'kor409_w4.score.json'))};C={**cell('kp'),**cell('w4')};I=sorted(P);rng=np.random.default_rng(0);J=rng.integers(len(I),size=(20000,len(I)))
print('wall - target, tokens',{t:(min(W[t].values()),max(W[t].values())) for t in W});E={}
for g,v in C.items():
    f={k:x[2] and len(x[1])<=W[P[k[0]][1]][P[k[0]][0]] for k,x in v.items()};S=Q4 if g=='W4' else Q;E[g]=np.array([[np.mean([f[i,k] for k in(0,1)]),np.mean([f[i,k] and S[f'{g}#{i}#{k}'] for k in(0,1)])] for i in I])*100;print(g,'ended, right inside the wall',E[g].mean(0).round(1),{c:E[g][[P[i][1]==t for i in I]].mean(0).round(1).tolist() for t,c in(('4','4K'),('8','8K'),('6','16K'))})
for a in('Oz','W4','HE','IW','AF','NT'):
    d=E[a]-E['Og'];b=d[J].mean(1);print(a,'- method: ended %+.2f [%.2f, %.2f], right %+.2f [%.2f, %.2f]'%(d[:,0].mean(),*np.percentile(b[:,0],[2.5,97.5]),d[:,1].mean(),*np.percentile(b[:,1],[2.5,97.5])))
