"""pr298.py (step 298b, p146): X and X5 = X with ONLY the 3 -> 2 bit step of the 162 slow heads (half life >= 32 tokens, no labels) 5 times as dear, as a real gradual queue on calibration texts 16 to 32 (x5 was found on texts 0 to 8)"""
import sys;sys.argv=[sys.argv[0],'d'];import loop294 as L,numpy as np
st,kv=L.xtab();sl=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/sets220.npz')['slow162'].astype(int);t=st.copy();t[sl,0]=t[sl,1]+5*(st[sl,0]-st[sl,1])
np.savez('../pr298.npz',names=['X','X5'],st=np.array([st,t]),kv=np.array([kv,kv]),sets=[-1,-1],lo=16,hi=32)
