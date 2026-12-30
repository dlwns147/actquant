"""mk317.py (host): STEP 317 (round i17: Codex, Gemini and the lead apart): under FILL a queue slot (264 B) and a bit of the matrix buy the same thing, less rounding noise a token. Is a head better off with more bits and fewer slots, and does the damage follow noise ~ 1 / period? Held plans, 8 calibration texts, window 3,072 to 5,120, as step 299. -> plansc17.npz
FROZEN before any output (read317.py):
 A  Codex's exchange at EQUAL bytes: every 2-bit head with 8 slots (7,488 B) becomes 3 bit with 3 slots (7,448 B), in X's last plans of 4K and 8K at .50. PASS: total KL <= .90 of the plain fill plan at BOTH lengths, 95 % upper end < 1; else dead as a rule for all heads
 B  law: KL of whole-state plans at one width against period P: KL(P) = KL(9) x 9 / P within a factor 1.25 at 3 and 4 bit = the closed form may price (bits, slots); else each pair is measured
 C  idle slots: 8 bit and 6 bit with 0 slots: KL a token <= 1.0 m nats = the queue of the high widths is free memory (2,112 B a head)
 D  Claude's rescale at the fold (ls) and the norm-keeping form: PASS if <= .90 of the plain plan at the last plans
Forecast (lead): A .75; B holds at 3, 4 bit, not at 2; C holds at 8 bit, not at 6; D ls worse than none (the noise already swells rows, ls shrinks them), norm worse"""
import numpy as np
a=np.load('../plansc4.npz');b=np.load('../plansc5.npz');g=lambda z,n:(z['s'][list(z['names']).index(n)].astype(int),z['k'][list(z['names']).index(n)].astype(int));N=[];S=[];K=[];Q=[];G=[]
def add(n,s,k,q,gn=0): N.append(n);S.append(np.array(s));K.append(k);Q.append(np.broadcast_to(q,768).astype(int).copy());G.append(np.full(768,gn))
_,k4=g(a,'all 3 fill')
for w,P in((8,(1,9)),(6,(1,3,9)),(4,(1,2,4,9)),(3,(1,2,4,9)),(2,(4,9,17))):
    for p in P: add(f'all {w} P{p}',np.full(768,w),k4,p)
for w in(3,2):
    for h,t in((1,'ls'),(2,'norm')): add(f'all {w} P9 {t}',np.full(768,w),k4,9,h)
for t,z,n in(('4K',a,'4436 fill'),('8K',b,'N8 11220 fill')):
    s,k=g(z,n);two=s==2;add(f'{t} plain',s,k,9);add(f'{t} 3b3s',np.where(two,3,s),k,np.where(two,4,9));add(f'{t} 2b3s',s,k,np.where(two,4,9));add(f'{t} ls',s,k,9,1);add(f'{t} norm',s,k,9,2)
    add(f'{t} high no slots',s,k,np.where(s>=6,1,9))
np.savez('../plansc17.npz',names=np.array(N),s=np.array(S).astype(np.int8),k=np.array(K),q=np.array(Q),g=np.array(G));print(len(N),N,np.unique(k4))
