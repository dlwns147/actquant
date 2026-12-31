"""mk362.py (host) = mk360.py on hy362.py (r4476: b16 was no floor, its FP16 scale underflowed; b10, b12, b16 now with FP32 scales, and arm fs = the 8-bit code with FP32 scales: r(fs) <= .5 = the FP16 scales make the loss). Changed 12-31 17:5x after a 600-token smoke of two texts and before any main output; every other rule as frozen: step 360 (round i26, all four apart name this test), WHY the 8-bit MATRIX CODE alone makes most of the KL of the starting codes on Falcon-H1R-7B (step 345: .994 of it; grows x 27 along the text), taken apart by changing the matrix code only: same texts, given tokens, KV exact, fold once in 9 writes.
Texts: the 8 of step 345 (H1R, 8,192 tokens), the 8 of rq322_nemo4b (Nemotron, 4,096). Arms (hy360.py):
 exact | E8 = as deployed (FP8 writes) | NX = the Qwen engine's own write rule (9th write exact, B in BF16; owed 36) | all below with EXACT waiting writes, so that only the matrix code differs:
 B = 8 bit as it is | b10 b12 b16 = more levels, same code (diagnosis: the ceiling stays 8 bit) | fresh = each fold codes the EXACT state, nothing carried on | ysc = own state on the exact state's grid | noref = no refit of the column scale (nothing clips) | row = largest value a row (nothing clips) | twin = B's error with a random sign an entry (same size, no bias) | sr = stochastic rounding (2611.01864, 2612.29580) | rs16 = set back to the exact state every 16 folds
Not the same as proposed: Claude's twin was Gaussian a head; a random sign keeps the size entry by entry. Gemini's rank-one 'unclipped' arm = noref: the code already starts from the column's largest value, only the refit can clip.
FROZEN 12-31 17:4x before output. KL to the reach of step 345 (Nemotron: whole text), pooled over 8 texts, bootstrap over texts; f = b16 = the floor of BF16 hidden states; r(X) = (X - f) / (B - f).
 0 readable: B / E8 in [.9, 1.1] and f <= .2 B; else told, no verdict.
 1 NX / E8 <= .5, interval below 1: our hybrid harness writes differently from the engine and that is the loss: repair first, measure shares again.
 2 r(fresh) <= .5, interval below 1 = BUILD-UP through the recursion; r(fresh) >= .7 at the lower end = ONE rounding of that size is enough (the model is that sensitive): then no codec of the recursion helps.
 3 under build-up: r(ysc) <= .5 = scale feedback; r(noref) or r(row) <= .5 = refit / clipping; r(twin) <= .3 and r(sr) <= .5 = one-sided bias of nearest rounding; r(twin) in [.5, 2] = independent noise. More than one may hold; none = told so. r(b10): 1/16 forecast by noise.
 4 worth: a deployable arm (NX against E8; noref, row, sr against B) <= .90 with the 98.75 % interval below 1 goes into the REAL queue at .50, prices taken again, a published one also into every rival. None = the 8-bit code stays, next is owed 25 (cuts priced from the lowered store).
KL on given texts, no answers."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
x='exact';A=[dict(name='exact'),dict(name='E8',state=8),dict(name='NX',state=8,nx=1,wq=['fp8','bf16']),dict(name='B',state=8,wq=x,cod='base')]+[dict(name=n,state=8,wq=x,cod=n) for n in('b10','b12','b16','fs','fresh','ysc','noref','row','twin','sr')]+[dict(name='rs16',state=8,wq=x,cod='base',rs=16)]
if __name__=='__main__':
    for m,s in(('h1r7','rq345_h1r7_'),('nemo4b','rq322_nemo4b_')):
        for i in range(8): J=json.load(open(P+f'{s}{i}.json'));assert len(J['rows'])==1;json.dump(dict(J,arms=A),open(P+f'rq362_{m}_{i}.json','x'))
        J=json.load(open(P+f'{s}{1 if m[0]=="n" else 2}.json'));json.dump(dict(J,arms=A,T=600),open(P+f'rq362s_{m}.json','x'))
