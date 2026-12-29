"""rk285.py (host, numpy; step 285): rk285.npz = place of every key row of every state head in the order in which rows are kept, int16 [24 layers, 32 heads, 128 keys]; r rows kept = the keys with rk < r. Read by the engine (state285.py), the checks and the verifier, so all use one file.
Order = kl284.py's rk: diag(qq) * diag(ss) of p277_fit.npz, largest first (energy of the reads times energy of the state along a key). Ties would make the order depend on the sort: refused"""
import os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));F='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/p277_fit.npz'
z=np.load(F);d=lambda k:np.einsum('jhii->jhi',z[k]);e=d('qq')*d('ss');assert e.shape==(24,32,128) and np.isfinite(e).all() and (e>=0).all()
assert all(len(np.unique(x))==128 for x in e.reshape(768,128)),'ties'
rk=(-e).argsort(-1).argsort(-1).astype(np.int16);assert (np.sort(rk,-1)==np.arange(128)).all()
o=os.path.join(H,'rk285.npz')
if os.path.exists(o): assert np.array_equal(np.load(o)['rk'],rk);print('rk285.npz on file is the same')
else: np.savez_compressed(o,rk=rk);print('rk285.npz written; share of read x state energy in the kept rows, median head:',{r:round(float(np.median((e*(rk<r)).sum(-1)/e.sum(-1))),4) for r in(112,96,80,64,48)})
