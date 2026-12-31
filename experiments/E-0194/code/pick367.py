"""pick367.py [DIR [OUT.json]] (host, numpy; step 367): the table of grid367.py (g367_0..2.jsonl in DIR: 2611.38968's own state code + PW) beside step 356's (GGA code + PW), and 2611.38968's choice at each cap -> pick367.json, which mk367.py reads. An existing file with another content is not replaced.
loss = mean over the 60 windows of NLL(cell) - NLL(exact, exact), paired, [paired bootstrap 95 %]. Choice, class N, cap ratio r: least loss among KV {4,3,2} x state {8,6,4,3,2} with
 state + 4 MiB window + (tokens / 128) blocks of 64 x KV[w] <= the row's own cap M at tokens = prompt + target length, in EVERY one of the cell's 400 rows (12-31 21:2x, p179; before: an empty prompt), state = 96 + 768 (2,048 b codes + 512 scale and zero + 2,112 write queue): 4 B a row, asym367.py says why. None fits: the pair that reaches farthest
Told beside it, not used: the choice if scale + zero were charged 8 B a row (FP32, as the engine holds them) or nothing (the paper's own memory column)"""
import os,sys,json,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path.append(H);import sched179 as S
D0='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b';D=sys.argv[1] if len(sys.argv)>1 else D0;OUT=sys.argv[2] if len(sys.argv)>2 else H+'/pick367.json'
KV,SB,SEEDS=(16,4,3,2),(16,8,6,4,3,2),(0,1,2);by=lambda b,sz=4:96+768*(2048*b+128*sz+2112)
def table(d,pre,word):
    R={}
    for s in SEEDS:
        for x in map(json.loads,open(f'{d}/{pre}_{s}.jsonl')): assert (x['n_docs'],x['prefill'],x['decode'],x['seed'])==(20,256,256,s) and not x['error_feedback'] and word in x['codec'],(pre,s,'not a row of the full run');R[x['kv_bits'],x['state_bits'],s]=np.array(x['per_doc_nll'])
    miss=[(k,b,s) for k in KV for b in SB for s in SEEDS if (k,b,s) not in R];assert not miss,(pre,'not complete, nothing is read',len(miss),miss[:6])
    N={(k,b):np.concatenate([R[k,b,s] for s in SEEDS]) for k in KV for b in SB};return {q:v-N[16,16] for q,v in N.items()},N[16,16]
V,E=table(D,'g367','hybridquant asymmetric');V0,E0=table(D0,'g356','GGA+PW');W=np.random.default_rng(1).integers(0,60,(10000,60));ci=lambda d:f'{d.mean():+.3f} [{np.percentile(d[W].mean(1),2.5):+.3f}, {np.percentile(d[W].mean(1),97.5):+.3f}]'
n=lambda w:'exact' if w==16 else str(w);print(f'exact / exact NLL: {E.mean():.4f}, step 356 {E0.mean():.4f}, largest difference of a window {np.abs(E-E0).max():.2e}\n\n{"KV":>5} {"state":>5}   {"their state code + PW":28s}   GGA code + PW (step 356)')
for k in KV:
    for b in SB: print(f'{n(k):>5} {n(b):>5}   {ci(V[k,b]):28s}   {ci(V0[k,b])}')
SPEC='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179';_R={}
def need(r,k):
    """(blocks at prompt + n_end, M) of the cell's 400 rows (p179: the cap gives a prompt block its 2-bit size only, so a KV width above 2 must be held against each row's own prompt)"""
    if (r,k) not in _R: _R[r,k]=[((len(x['prompt_ids'])+x['n_end'])//128,x['meta']['M']) for s in '01' for x in json.load(open(f"{SPEC}{dict(N4='r',N8='u',N16='v')[k]}{round(100*r)}G{s}.json"))['rows']];assert len(_R[r,k])==400
    return _R[r,k]
def pick(r,k,sz=4):
    R=need(r,k);cap=S.cap(r,k,0);use1=lambda p,q:by(p[1],sz)+S.WIN+q*64*S.K9.KV[p[0]];use=lambda p:max(use1(p,q)/M for q,M in R)*cap;A=[(w,b) for w in KV[1:] for b in SB[1:]];F=[p for p in A if all(use1(p,q)<=M for q,M in R)]
    return (min(F,key=lambda p:V[p].mean()) if F else min(A,key=use)),F,use,cap
P={};print('\nchoice at each cap (KV bit, state bit)')
for r in(.5,.6,.7,.8):
    for k in('N4','N8','N16'):
        p,F,use,cap=pick(r,k);P.setdefault(k,{})[str(round(100*r))]=dict(kv=p[0],state=p[1],state_bytes=by(p[1]),loss=float(V[p].mean()),fits=bool(F));near=sorted((x for x in F if x!=p),key=lambda x:V[x].mean())[:2]
        print(f'r {r:.2f} {k}: {p} loss {ci(V[p])}, {use(p)/cap:.3f} of the cap'+('' if F else ' (NO pair holds the full length: the one that reaches farthest)')+''.join(f'; next {x} {ci(V[x]-V[p])} above' for x in near)+f' | scale + zero at 8 B a row (FP32, as held): {pick(r,k,8)[0]}, not charged: {pick(r,k,0)[0]}')
t=json.dumps(dict(table='g367',charge='4 B a row of 128',pick=P),indent=1)
if os.path.exists(OUT) and open(OUT).read()!=t: sys.exit(OUT+' is on file with other content: not replaced')
open(OUT,'w').write(t);print('->',OUT)
