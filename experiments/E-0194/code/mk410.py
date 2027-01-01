"""mk410.py (host): specs of step 410 for hy410.py: texts, prompts and cuts of step 377 (rq377L_0..7: 7,400 to 7,540 tokens, verdict; rq377_0..7: about 2,650, beside), other arms. rq410s = smoke (rq377s)
QUESTION (round i39, Codex): can the rounding error of the state's matrix be caught by the waiting writes it is stored beside, at the same bytes, and does the loss fall?
FROZEN 2027-01-01 19:2x before any output. Ratio = KL summed over texts and tokens / P/1's (plain nearest, every write), texts resampled, simultaneous over K W L E V Z
 PASS an arm <= .90 with its upper end below 1 on the 8 long texts, same direction on the 8 short ones
 DROPPED AS A METHOD although it passes if no arm is at or below the published once-in-9 rule (P/9): then that one is the stronger repair; only an arm that adds to P/9 (a second step, written only if one passes here) would be ours
 READING OF THE CAUSE  K against L: the newest write is special (Codex) or any right vector does; W / K: only the cut's rounding matters or every encode; E, Z = the most that eight vectors of either side can take; V, Z the key side (E-0188: along the current query harmful)
 B / U: the same with no cut at all (8 bit)
 AMENDED 2027-01-01 19:3x on p200, before any output but the smoke: the clause DROPPED is withdrawn. Once in 9 folds all eight writes before it encodes, so no live write is left to take the residual and "on top of P/9" cannot be built; and P/9's KL of .39 lost answers (step 399 d: -3.0 [-6.0, 0.0]), so KL against P/9 rules nothing out. An arm that passes goes to ANSWERS against the same plan with the plain code; once in 9 (Of) stands beside. KL alone credits nothing
Forecast (lead): caught .01 to .03 by one vector, .08 to .15 by eight; K .98, L .98, E .90, V 1.02, Z .95, W 1.00, P/9 .39: no arm passes, or E just; Codex: K passes, better than L"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';A=['exact']+[c+'/1' for c in 'PKWLEVZUB']+['P/9']
for a,b in [('rq377s','rq410s')]+[(f'rq377L_{i}',f'rq410L_{i}') for i in range(8)]+[(f'rq377_{i}',f'rq410_{i}') for i in range(8)]:
    J=json.load(open(P+a+'.json'));J.update(arms=A,rule='mk410.py');json.dump(J,open(P+b+'.json','x'));print(b,len(J['rows']),J['rows'][0]['rid'],len(J['rows'][0]['gen']))
