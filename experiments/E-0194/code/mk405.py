"""mk405.py [write] (host; step 405, diagnostic arm R1): which of two things makes the start at 8 bit lose when the state is coded at every write (Z9 - Z1 +3.5 [1.8, 5.3], read399z.py). Nothing lowered, KV 4 bit, prompt exact, constants zero, the 100 texts, seeds, 35 slots and 103 rows (carry()) of step 399 b, stop at 10,881 tokens:
 Z1 on file  matrix rounded at every write; the left vectors (beta k) of the 8 waiting writes decayed and re-coded to FP8 at every write (v is coded once, its bytes are only moved)
 Z9 on file  8 waiting writes kept as written (k BF16, v FP8 once, gates), all folded at the 9th, matrix rounded once in 9
 R1 new      waiting writes as Z9, a rolling window; the oldest folded and the matrix rounded at every write by Z9's encode (kern405.py)
 q179kwR1 = q179kwZ9's rows with wr 'roll' (carriers stay Z9: 'fill')     s405 = 8 rows R1 R1 Z9 Z1 Z1 Z9 R1 R1, 4 slots, the texts, lengths and places of s399z     s405o = the same with Z9 in the places of R1 (test405.py compares)
FROZEN before any output of R1: bar 1.9 lines of 100 with the interval above 0, texts resampled; two parts, so 97.5 % each (together 95 %); the 95 % interval, lines both wrote and recall slips beside
 MATRIX = Z9 - R1: passes = repeated rounding of the matrix costs accuracy          WAITING = R1 - Z1: passes = the form of the waiting writes does (left vectors re-coded + the order erase / round; v is FP8 once in both)
 Upper end of the 97.5 % interval < 1.9 = that part is not the loss. Neither passes = the gap is not split by this run. MATRIX + WAITING = Z9 - Z1 by construction: no third result
 What else differs, squared read error on the recorded inputs of rec200, 384 heads, 257 writes, nothing lowered (torch, seen before the freeze; Z9 1, R1 1.9 to 2.5, Z1 about 10):
  Z9 - R1  the write in hand enters Z9's fold with v unrounded, 1 write in 9 (about 10 % of Z9's error); R1 always reads 8 waiting writes behind the last rounding, Z9 0 to 8
  R1 - Z1  Z1 with exact left vectors has 0.96 to 0.99 of R1's error: the order erase / round, Z1's 8 encodes before any write leaves, and the matrix the scales are fitted to are small beside the re-coding
A diagnostic: R1 is no arm of the method and no baseline"""
import json,sys,mk399z as Z
def row(x,k,n=None):
    if k!='R1': return Z.row(x,k,n)
    y=Z.row(x,'Z9',n);m=y['meta'];assert y['rid'].count('79kwZ9')==1 and m['wr']=='fill'
    y['rid']=y['rid'].replace('79kwZ9','79kwR1');m.update(arm='d79kwR1',label='step405',by='step 405: R1, constants zero, prompt exact',wr='roll');return y
if __name__=='__main__':
    P=Z.A.P;X=json.load(open(P+'q179ku8G.json'))['rows'];F=json.load(open(P+'q179kwZ9.json'));h={q:v for q,v in F.items() if q!='rows'};T=Z.carry([row(x,'R1') for x in X],X)
    free=lambda y:json.dumps(dict(y,rid=0,meta={k:v for k,v in y['meta'].items() if k not in('arm','label','by','wr')}),sort_keys=True);assert [free(a) for a in T]==[free(b) for b in F['rows']] and h['mf']==35
    S=dict(q179kwR1=dict(h,rows=T));E=(320,400,480,560,600,360,700,440);O=('R1','R1','Z9','Z1','Z1','Z9','R1','R1')
    for n,o in(('s405',O),('s405o',[k.replace('R1','Z9') for k in O])): S[n]=dict(h,mf=4,rows=[row(x,k,e) for x,k,e in zip(X,o,E)])
    for n,s in S.items(): print(n,len(s['rows']),s['mf'],{w:sum(r['meta']['wr']==w for r in s['rows']) for w in('each','fill','roll')},{r['n_end'] for r in s['rows']});('write' in sys.argv) and json.dump(s,open(P+n+'.json','x'))
