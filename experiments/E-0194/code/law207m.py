"""law207m.py: the five one-width runs of law207w.py (law207.py, one width a card) -> E-0194/b/s207l.jsonl.npz and out/coef/V207_cmp.npz, as law207.py writes them"""
import os,numpy as np
A='/SSD/actquant_rloop/';W=(8,6,4,3,2);K=(0,2,4,8);R=[np.load(f'{A}E-0194/b/s207l{w}.jsonl.npz') for w in W];sv=dict(heads=R[0]['heads'],W=np.array(W),K=R[0]['K'])
for w,r in zip(W,R):
    assert r['W'].tolist()==[w] and np.array_equal(r['heads'],sv['heads']) and len(r['heads'])==768;sv.update({k:r[k] for k in r.files if k.startswith(f'{w}|')})
bh,ch=(np.concatenate([r[k] for r in R]) for k in('bh','ch'));assert bh.shape==(5,4,24,32) and np.isfinite(bh).all() and np.isfinite(ch).all();np.savez(A+'E-0194/b/s207l.jsonl.npz',**sv,bh=bh,ch=ch)
f=A+'E-0191/out/coef/V207_cmp.npz';assert not os.path.exists(f),f;np.savez(f+'.tmp.npz',W=np.array(W),K=np.array(K),bh=bh,ch=ch,kap=np.array(.5),tau=np.array(.05),texts=np.array(['d2001S','d2006S']));os.replace(f+'.tmp.npz',f);print('law207 merged ->',f)
