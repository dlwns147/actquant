"""grid173.py [DIR]: step 173, 2611.38968 on our width menu. Reads g173_0..2.jsonl (run173.sh), prints the loss of every combination and the paper's choice at each cap.
PROCEDURE (theirs, par. 4.4 to 4.5): loss = mean over windows of NLL(cell) - NLL(16, 16), paired; bytes = state b / 8 x |S| + scales + KV bytes a token x tokens; the pick at a cap = least loss among cells that fit at the last token. Loss measured at 512 tokens and held for longer texts, as they do
FROZEN before any output: the pick alone goes to accuracy at N4, N8, N16. If a second cell that fits has a loss whose paired 95 % interval against the pick holds 0, the one with more state bits is run and the tie is said. State 16 and KV 16 are references, never a choice (user: state at most 8 bit, KV 4 / 3 / 2)
CAP      largest text: prompt p <= 300 is in each text's own cap and in its bytes; here p = 128 stands for all (cap: 128 (n // 128 - 1) rule of our arms), checked per text by mk166u.py go"""
import json,sys,numpy as np
D=sys.argv[1] if len(sys.argv)>1 else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';PB,WIN,B2,NS=6998368,8388608,598016,24*32*128*128
R={}
for s in(0,1,2):
    for x in map(json.loads,open(f'{D}g173_{s}.jsonl')): assert x['n_docs']==20 and x['decode']==256 and not x['error_feedback'];R[x['kv_bits'],x['state_bits'],s]=np.array(x['per_doc_nll'])
KV,SB=(16,4,3,2),(16,8,6,4,3,2);assert set(R)=={(k,b,s) for k in KV for b in SB for s in(0,1,2)},'not complete, nothing is read'
V={(k,b):np.concatenate([R[k,b,s]-R[16,16,s] for s in(0,1,2)]) for k in KV for b in SB};W=np.random.default_rng(1).integers(0,60,(10000,60));ci=lambda d:f'{d.mean():+.3f} [{np.percentile(d[W].mean(1),2.5):+.3f}, {np.percentile(d[W].mean(1),97.5):+.3f}]'
print('loss over the unquantized memories, nats a token, 60 windows; NLL there',round(float(np.concatenate([R[16,16,s] for s in(0,1,2)]).mean()),3))
for k in KV: print(f'KV {k:2}: '+' | '.join(f'state {b} {ci(V[k,b])}' for b in SB))
use=lambda k,b,n:NS*b//8+393216+64*(32*k+8)*n
for c,L in(('N4',5120),('N8',12288),('N16',24576)):
    n=L+128;cap=PB+WIN+B2*max(0,(n-128)//128);F={q:V[q] for q in V if 16 not in q and use(*q,n)<=cap};p=min(F,key=lambda q:F[q].mean())
    print(f'{c}: fit {sorted(F,reverse=True)} of 15; PICK KV {p[0]} + state {p[1]}, {use(*p,n)/cap:.3f} of the cap, loss {ci(V[p])}; others against it: '+', '.join(f'{q} {ci(F[q]-F[p])}' for q in sorted(F,key=lambda q:F[q].mean())[1:4]))
