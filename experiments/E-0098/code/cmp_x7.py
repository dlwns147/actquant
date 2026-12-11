"""E-0098 exec_7: read the batch tests (run from the experiment folder: python3 code/cmp_x7.py)."""
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/../results')
import json,glob,os
L=lambda f: json.load(open(f))['items'] if os.path.exists(f) else None
def cmp(a,b,name,n=None):
    x,y=L(a),L(b)
    if x is None or y is None: print(name,'missing'); return
    tok=sum(x[k]['gen'][:n]==y[k]['gen'][:n] for k in x)
    fd=[next((i for i,(p,q) in enumerate(zip(x[k]['gen'],y[k]['gen'])) if p!=q),None) for k in x]
    print(name,f'tokens identical {tok}/{len(x)}','first diff',fd)
cmp('exec_7/batch_U2_B16.json','exec_7/batch_A1e97_B16.json','arena U2 vs engine97 A1 (1024)')
cmp('exec_6/batch/A1_B16_full.json','exec_7/batch_A1e97_B16.json','exec_6 A1 full vs fixed engine97 (600)',600)
for c in ('A3','S2','S3','S4'): cmp(f'exec_7/batch_{c}_Bmax.json',f'exec_7/batch_{c}_B1.json',f'{c} Bmax vs B1')
for f in sorted(glob.glob('exec_7/batch_*.json')):
    d=json.load(open(f)); print(os.path.basename(f), {k:(round(d[k],2) if isinstance(d[k],float) else d[k]) for k in ('nB','tok_per_s','peak_gib','slice_kv_gib','state_bytes_per_seq','sec')})
