"""smoke285.py (container or host; numpy; step 285): run s285 (joint285.py, kern285.py) against run s285v (the present path: joint207.py, kern207.py). -> 'smoke285 PASS' | 'smoke285 FAIL'
 rows 0 to 2 (every head at 128 key rows, arm X's steps as "w"): tokens, step records, laws against the reference row, crc32 of every head's codes, scales and queue at every block end, bytes, KV widths, arrivals and errors of conversions: equal, bit for bit
 rows 3 to 7 (rows dropped): the driver looked at the dropped rows after every step and at the matrices after every cut; records finite. The KL a token is told, not judged"""
import json,sys,numpy as np
O=sys.argv[1] if len(sys.argv)>1 else '/SSD/actquant_rloop/E-0194/b';a,b=f'{O}/s285_pk.jsonl',f'{O}/s285v_pk.jsonl';A,B=([json.loads(l) for l in open(f)] for f in(a,b));bad=[];K=3;z=lambda s:(np.load(a+s,allow_pickle=True),np.load(b+s,allow_pickle=True));assert len(A)==len(B)==8 and [x['rid'] for x in A]==[x['rid'] for x in B]
def eq(n,x,y): (x.shape==y.shape and np.array_equal(x,y,equal_nan=x.dtype.kind=='f')) or bad.append((n,'differs at',int((x!=y).sum()) if x.shape==y.shape else (x.shape,y.shape)))
for i in range(K):
    for k in('gen','st','prompt_ids','seed'): A[i][k]==B[i][k] or bad.append((k,'row',i,'first at',[q for q,(u,v) in enumerate(zip(A[i][k],B[i][k])) if u!=v][:1] if k in('gen','st') else ''))
u,v=z('.sx.npz')
for x in A[:K]: eq(('sx',x['rid']),u[x['rid']],v[x['rid']])
p,q=z('.s159.npz');h=p['hcrc'];assert h.ndim==4 and h.shape[0]==8,'no crc: E285_CRC=1 is needed';eq('codes, scales, queue by crc',h[:K],q['hcrc'][:K]);n=int((h[:K]!=0).sum());n>3*24*32*4 or bad.append(('few states looked at',n))
for k in('arr','err'): eq(k,p[k][:,:K],q[k][:,:K])
p,q=z('.j107.npz')
for k in('ledger','pw'): eq(k,p[k][:K],q[k][:K])
s=np.load(a+'.s285.npz');c=dict(zip(s['chk_names'].tolist(),s['chk'].tolist()));N=sum(len(x['gen'])-1 for x in A[3:]);kl=u['COL'].tolist().index('kl_pq')
if not(c['tests']>=.8*N and c['decodes']>=.8*N/16 and c['row_cuts']>0 and all(c[k]==0 for k in('scale','decoded','back','bad'))): bad.append(('look at the dropped rows',c,N))
all(np.isfinite(u[x['rid']]).all() and np.isfinite(np.array(x['st'],float)).all() for x in A) or bad.append(('a record is not finite',))
print(f'[smoke285] r = 128: {sum(len(x["gen"]) for x in A[:K])} tokens of {K} rows, {n} head states by crc, step records, laws, bytes against the present path:','EQUAL' if not bad else 'see below');print('[smoke285] dropped rows:',c);print('[smoke285] KL to the reference row, m nats a token (rows dropped | the same widths, all rows):',{x['meta']['arm'][4:]:(round(1e3*float(u[x['rid']][:,kl].mean()),2),round(1e3*float(v[x['rid']][:,kl].mean()),2)) for x in A[1:]})
for x in bad: print('[smoke285]',x)
print('smoke285','PASS' if not bad else 'FAIL');sys.exit(bool(bad))
