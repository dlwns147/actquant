"""mk345.py (host): step 345, WHAT in the 8-bit state store of Falcon-H1R-7B makes the KL (step 341: state 8 bit alone .948 [.921, .967] of the starting codes' KL; cutting the state further adds only .17 of the queue's)? A coded head = matrix codes (rounded once in 9 writes) + eight waiting writes u, B in FP8 (up to 6 % off a value, whatever the width of the matrix; folded in, the error stays). Same 8 texts, given tokens, KV exact but in SPi:
exact | E8 = 8-bit matrix, FP8 writes (step 341) | E8w = 8-bit matrix, exact writes | Qo = matrix exact, FP8 writes | E8i = 8-bit matrix, INT8 writes (same bytes: one 8-bit code a value, one scale a vector) | SPi = our real queue SP with INT8 writes (SP itself: step 338, on file)
FROZEN 12-31 15:4x before output, KL to SP's reach, pooled, bootstrap over 8 texts:
 cause: Qo / E8 >= .5 with the lower end > .33 = the waiting writes carry it; E8w / E8 likewise = the matrix codes; both or neither = told so.
 worth: SPi / SP <= .90 with the interval below 1 = the FORMAT OF THE WAITING WRITES is a lever for the whole queue on this model (contribution 2): then prior check, then the same on Qwen (KL, then counters) and Nemotron. E8i / E8 told beside. KL on given texts, no answers. The rivals keep FP8 as published (PW of GGA+PW); a gain here is the codec's, not the allocation's."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for i in range(8):
    J=json.load(open(P+f'rq338_h1r7_a50_{i}.json'));s={a['name']:a for a in J['arms']}['SP']
    A=[dict(name='exact'),dict(name='E8',state=8,ev=[]),dict(name='E8w',state=8,wq='exact',ev=[]),dict(name='Qo',wq='fp8',ev=[]),dict(name='E8i',state=8,wq='int8',ev=[]),dict(s,name='SPi',wq='int8')];json.dump(dict(J,arms=A),open(P+f'rq345_h1r7_{i}.json','x'))
