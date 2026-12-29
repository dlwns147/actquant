"""fit277.py (host): step 277, sum the moments of parts A -> p277_fit.npz"""
import glob,numpy as np
O='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/out/f/';Z=[np.load(f) for f in sorted(glob.glob(O+'p277_A_*.npz'))]
co=np.concatenate([z['co'] for z in Z],1);print('texts',co.shape[1]);assert co.shape[1]==16
np.savez(O+'p277_fit.npz',**{k:sum(z[k].astype(np.float64) for z in Z) for k in('kk','qq','ss')},co2=(co**2).mean(1),r0=-co.sum(-1))
