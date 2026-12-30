"""mk322a.py KEY MODEL_DIR (host): step 322 b, texts and specs on the uncompressed model's own gate answers. KEY nemo4b | tinyr | falc15b
TEXTS  answers that ENDED with >= 3,072 tokens, drawn by a fixed seed, tasks in turn (counters, KOR logic, maths, puzzles; a task without texts is passed over): set A 8, set B 8, set C 8 (C = 4,096 or more where there are, for the real queue later). No text in two sets
SPECS  hy322a_KEY_{0..3}  hyb322c.py, set A, 2 texts each, T 3,072: exact, then every write / once in 9 at 8 6 4 3 2 bit
       pr322_KEY_{0..3}   hy322.py price, sets A and B, 4 texts each, 8 label draws
RULES (round i19, frozen before any output) (a) sum of KL over tokens and texts, once in 9 / every write <= .70 at 6 AND 4 bit; interval over texts told
       (b) forecast from set B prices, half of the squared sum; measured = whole state once in 9 on set A: measured / forecast in [.5, 2] at 6, 4, 3 bit. The same with set A's own prices is told beside (text apart from first order)"""
import json,sys,os,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';key,m=sys.argv[1:3];n='gate322_'+key;X={r['rid']:r for r in json.load(open(D+f'E-0191/specs/{n}.json'))['rows']};O={q['rid']:q for q in map(json.loads,open(D+f'E-0194/b/{n}.jsonl'))};rng=np.random.default_rng(322)
by={t:[k for k in rng.permutation(sorted(X)) if X[k]['task']==t and O[k]['stopped'] and len(O[k]['gen'])>=3072] for t in('cnt','kor','math','zebra')};print({t:len(v) for t,v in by.items()})
def take(c,mn=0):
    r=[]
    while len(r)<c:
        n0=len(r)
        for t in by:
            k=next((k for k in by[t] if len(O[k]['gen'])>=mn),None)
            if k and len(r)<c: r.append(k);by[t].remove(k)
        if len(r)==n0:
            if mn: mn=0
            else: break
    return r
C=take(8,4096);A=take(8);B=take(8);assert len(C)==len(A)==len(B)==8,(len(A),len(B),len(C));row=lambda k,T:dict(rid=k,prompt_ids=X[k]['prompt_ids'],gen=O[k]['gen'][:T]);md='/dev/shm/aqrl_hyb/'+m
def out(name,s):
    with open(D+f'E-0191/specs/{name}.json','x') as f: json.dump(s,f)
    print(name,[r['rid'] for r in s['rows']])
for i in range(4):
    out(f'hy322a_{key}_{i}',dict(model=md,T=3072,arms=[[16,1]]+[[b,p] for b in(8,6,4,3,2) for p in(1,9)],rows=[row(k,3072) for k in A[2*i:2*i+2]]))
    out(f'pr322_{key}_{i}',dict(model=md,T=3072,draws=8,rows=[row(k,3072) for k in (A+B)[4*i:4*i+4]]))
json.dump(dict(A=A,B=B,C=C,len={k:len(O[k]['gen']) for k in A+B+C},prompt={k:len(X[k]['prompt_ids']) for k in A+B+C}),open(f'../info322_{key}.json','x'))
