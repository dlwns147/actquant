"""pool433.py (host, files only; round i53, Claude's open case d): does KV precision INSIDE the wall still hold content at .50? Arms with KV never cut (4 bit) and a state never lowered, all on file: Oz (8-bit state, 2 draws), Yw Yx (8-bit, every write, 4 draws), Ye Yf (exact, 4 draws); right only if ended inside the method's own wall. 8K maths + puzzles against Og Ov (4 draws)
RULE written before running (Oz's and Ye's single readings were known: post hoc): the 8-bit-state arms pooled (6 draws: uncut KV alone) and all three pooled (10 draws); upper 95 % end < 3 in both: case d closed on this cell. KOR logic: Oz - method on file, +2.9 [-0.2, 6.0] uncut to the target length, inside the wall in ceil422.txt
Limits: 60 slots against 100; one cell; items' draws together"""
import numpy as np,read429 as R
B=R.load(('Og','Ov'))['rwall'];Z,Y,E=(R.load(p)['rwall'] for p in(('Oz',),('Yw','Yx'),('Ye','Yf')));g=np.random.default_rng(433);T=R.T
c=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(d[g.integers(len(d),size=(40000,len(d)))].mean(1),(2.5,97.5)))
for n,x in(('Oz',Z),('W1 uncut',Y),('exact uncut',E),('uncut KV, 8-bit state: 6 draws',np.hstack([Z,Y])),('all three: 10 draws',np.hstack([Z,Y,E]))):
    d=x.mean(1)-B.mean(1);print(n,'%.1f - %.1f'%(x.mean(),B.mean()),c(d),'| maths',c(d[T=='math']),'| puzzles',c(d[T!='math']))
