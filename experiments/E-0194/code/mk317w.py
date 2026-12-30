"""mk317w.py (host): owed 15 (p158), first half: the whole-state runs (all 768 heads at one (bits, period), KV 4 bit) missing in step 317 a: 2 bit P 2 (was borrowed from the pricing runs) and 8 bit P 2, P 4 (were a power law), with 2 bit P 9 again as the repeat check (within 2 % of sched317.MEAS) -> plansc23.npz, texts 0 to 8 as c17, c19.
Then: ratio317's Cw from whole-state runs alone, its end plans' KL on texts 16 to 32 against C2 and P1+ (made only when these are read)"""
import numpy as np
z=np.load('../plansc19.npz');L=[(2,2),(2,9),(8,2),(8,4)];n=len(L);f=lambda i:np.array([[x[i]]*768 for x in L])
np.savez(open('../plansc23.npz','xb'),names=np.array([f'all {w} P{p}' for w,p in L]),s=f(0).astype(z['s'].dtype),k=np.repeat(z['k'][:1],n,0),q=f(1).astype(z['q'].dtype),g=np.zeros((n,768),z['g'].dtype));print('4 plans')
