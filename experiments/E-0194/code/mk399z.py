"""mk399z.py [write] (host; step 399 b, the branch START of round i32): what of the starting loss is the WRITE RULE. Counters, the 100 texts and seeds of arm Oz, nothing ever lowered (dummy table as mk339.py), prompt run exact in all, constants zero (refill399z.py), one program, 35 slots (103 rows: carry()), stop at 10,881 tokens:
 Z1 state 8 bit at every write, KV 4 bit (= Oz's store)   Z9 state 8 bit once in 9 writes, KV 4 bit   E1 state 8 bit at every write, KV BF16   EX state FP32, KV BF16
 s399z = 8 rows, two of each, 4 slots, 320 to 700 tokens (smoke)
FROZEN 2027-01-01 11:0x before output, but AFTER the old rows were read beside Oz (read399b.txt: C8 - Oz +3.08 [0.75, 5.31], EF - Oz +4.21 [1.77, 6.58], with write correction and prompt mixed in): bar 1.9 lines with the interval above 0, lines both wrote beside it
 WRITE RULE: Z9 - Z1. Passes = the repeated rounding at 8 bit is the loss of the start; the number goes to the user with question 4. Upper end < 1.9 = it is not, and the older difference was correction or prompt
 KV: E1 - Z1 by the same bar. ALL: EX - Z1. LEFT AFTER THE RULE: EX - Z9, upper end < 1.9 = once in 9 writes leaves nothing to win at 8 bit
 Duplicate: Z1 - Oz (same store, other program and slots) must hold 0
Once-in-9 coding is near published work (ReplaySSM 2610.13778, DeltaLog 2608.15533): a cause, not a claim. Forecast: Z9 - Z1 +2.5, E1 - Z1 0, EX - Z1 +3.5"""
import json,sys,mk339 as A
def row(x,k,n=None):
    y=A.row(x,{'Z1':'C8','Z9':'C8','E1':'E8','EX':'EE'}[k],n);a=A.KINDS and {'Z1':'kvC8','Z9':'kvC8','E1':'kvE8','EX':'kvEE'}[k];m=y['meta'];assert y['rid'].count('79'+a)==1
    y['rid']=y['rid'].replace('79'+a,'79kw'+k);m.update(arm='d79kw'+k,label='step399b',by=f'step 399 b: {k}, constants zero, prompt exact');m['wr']='fill' if k=='Z9' else 'each';return y
def carry(R,X):
    """three once-in-9 rows more (texts 0 to 2 again, rid cnt_900.., left out by the reader), one a wave, in EVERY arm: the checks want a fold (verify300.py), and a batch of exact states alone installs no prompt counter (mk339b.py)"""
    for k in range(3): x=row(X[k],'Z9');x['rid']=x['rid'].replace(f'cnt_00{k}',f'cnt_90{k}');x['group']=x['group'].replace(f'00{k}',f'90{k}');R.insert(35*k,x)
    assert len({r['rid'] for r in R})==103;return R
if __name__=='__main__':
    D=json.load(open(A.P+'q179ku8G.json'));O=json.load(open(A.P+'q179kr6Oz.json'));X=D['rows'];assert all(a['prompt_ids']==b['prompt_ids'] and a['seed']==b['seed'] for a,b in zip(X,O['rows'])) and len(X)==len(O['rows'])==100
    h=dict({q:v for q,v in D.items() if q!='rows'},ledger_state=D['pb'],cmp='U8o',mid=O['mid']);S={f'q179kw{k}':dict(h,mf=35,rows=carry([row(x,k) for x in X],X)) for k in('Z1','Z9','E1','EX')}
    S['s399z']=dict(h,mf=4,rows=[row(x,k,n) for x,k,n in zip(X,('EX','E1','Z9','Z1','Z1','Z9','E1','EX'),(320,400,480,560,600,360,700,440))])
    for n,s in S.items(): print(n,len(s['rows']),{(r['meta']['wr'],r['meta'].get('x'),r['meta'].get('xkv'),r['n_end']) for r in s['rows']});('write' in sys.argv) and json.dump(s,open(A.P+n+'.json','w' if n=='s399z' else 'x'))
