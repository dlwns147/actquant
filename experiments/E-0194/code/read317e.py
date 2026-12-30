"""read317e.py (host): STEP 317 e, real gradual queues, given text, KL(exact state, KV 4 || row) summed from G's first cut to the reference's first cut, 40 texts, cap .50, N4 and N8. Written 12-30 22:4x, before any of its runs
 arms: G 8 slots fixed; Q (bits, slots >= 1) by head prices; C one common period ratio a width (pair_priceC.npz); S the plain swap searched the same way
FROZEN: ANSWERS  Q / G whole span <= .92 with the upper end < 1 at N4 AND N8 -> free generation of Q (or C) against G
        SEARCH   Q / S upper end < 1 at N4 or N8, and lower end not > 1 at the other -> the free choice of format is credited, else the plain swap goes forward
        PRICE    C / Q <= 1.02 at both -> the method takes C (whole-state runs only); lower end > 1 at one -> head prices stay; else open, C preferred only if nothing separates them
 VOID a batch whose log shows a code moved between folds. The probe (layers 0, 7) runs in batch 1 only: with it on in every run a step took 4 to 6 times as long (stopped 12-30 22:53 after some 300 steps, no output read); in the others a corrupted head must show as a row whose KL a token jumps: rows with a 128-token mean above 10 x the arm's own median at that token are listed and looked at before the verdict counts
Forecast (lead): Q / G .82 / .84, Q / S .92 / .91, C / Q 1.03 / 1.02. Limits: a given text, KL is not answers (G - X lost 3.5 points at N8 .50 though its KL was .634 of X's)"""
import re,pairsx as P,numpy as np
for k in (1,):
    t=open(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/logs/q179c50V_fQ{k}.log').read();m=re.findall(r'heads looked at between folds (\d+), codes moved (\d+)',t);assert m and int(m[-1][0])>0 and int(m[-1][1])==0,(k,'VOID or probe not on',m)
M,rc=P.load('q179c50V_fQ','../info317e.json','_300g',ext='.jsonl.sxe.npz');print('texts',len(rc),'arms',sorted(M))

for a in sorted(M):
    B={g:np.add.reduceat(x,np.arange(0,len(x)//128*128,128))[:e//128]/128 for g,(x,t,e) in M[a].items() if len(x)>=256};n=max(map(len,B.values()))
    for i in range(n):
        v={g:b[i] for g,b in B.items() if len(b)>i};md=np.median(list(v.values()))
        if len(v)>=8:
            for g,y in v.items():
                if y>10*md and y>.05: print('JUMP',a,g,'token',i*128,'%.3f against median %.4f nats a token'%(y,md))
P.show(M,rc,(('Q','G'),('S','G'),('C','G'),('Q','S'),('C','Q'),('C','S')),'G');r=lambda u,v:[P.ratio(M,rc,u+c+'_50',v+c+'_50',0.,True,'G'+c+'_50') for c in('N4','N8')]
a,s,c=r('Q','G'),r('Q','S'),r('C','Q');print('ANSWERS' if all(x[0]<=.92 and x[2]<1 for x in a) else 'NO ANSWERS RUN');print('SEARCH CREDITED' if any(x[2]<1 for x in s) and not any(x[1]>1 for x in s) else 'PLAIN SWAP GOES FORWARD');print('PRICE:','TAKE C' if all(x[0]<=1.02 for x in c) else 'HEAD PRICES STAY' if any(x[1]>1 for x in c) else 'OPEN')
