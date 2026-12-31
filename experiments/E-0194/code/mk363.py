"""mk363.py (host): step 363, by the --then of round i26 (a deployable code passes: its real queue at .50 with prices taken again, a published one in every rival too). Written 12-31 18:5x after 6 of 8 H1R texts of step 360 were seen (stochastic rounding, sr, 5 to 8 % of the KL of the code as it is; a random sign on the same error likewise: one-sided error of nearest rounding), before the last two and before any output of this step.
hy363.py: basis slot 1 = the SAME codec (scales, refit, bytes) with its last rounding stochastic (2611.01864, 2612.29580: published, not ours); FP8 waiting writes and fold once in 9 as deployed; KV exact here.
(a) rq363_{h1r7,nemo4b}_0..7: the 8 texts of step 360 each; whole state held at 8 6 4 3 2 bit, nearest (n) and stochastic (s). KL to the exact state over the whole text (H1R: 8,192, not cut to SP's reach: no queue here), pooled, bootstrap over texts, 99 % intervals (five widths).
 FROZEN: s_w / n_w <= .90 with the interval below 1 = stochastic rounding is better at that width on that model; above 1 with the interval = nearest stays there; else open. Parity: n8 = E8 of step 360 (same arm, within 1 %). Forecast: 8 and 6 bit <= .3 on H1R, 4 bit < 1, 3 and 2 bit > 1 (the noise is 1.4 x larger, and clipping keeps the bias); Nemotron weaker.
(b) pr363_h1r7_0..7 = pr328's 16 texts, prices of every head at every width under BOTH roundings (stored-path price).
(c) mk363q.py, after (b), before its output: real queues at .50 on the 8 texts of rq328_h1r7_a50: SP (nearest), SS (stochastic at every width), SB (each head and width takes the rounding with the lower price: one queue, no width chosen by hand), and PM-KVQ on GGA+PW with the same codec as SS / SB, so that allocation is read at equal codec."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
A=[dict(name='exact')]+[dict(name=k+str(w),state=w,**({'basis':1} if k=='s' else {})) for w in(8,6,4,3,2) for k in 'ns']
for m in('h1r7','nemo4b'):
    for i in range(8): J=json.load(open(P+f'rq362_{m}_{i}.json'));json.dump(dict(J,arms=A),open(P+f'rq363_{m}_{i}.json','x'))
    J=json.load(open(P+f'rq362s_{m}.json'));json.dump(dict(J,arms=A,T=300),open(P+f'rq363s_{m}.json','x'))
for i in range(8): J=json.load(open(P+f'pr328_h1r7_{i}.json'));json.dump(J,open(P+f'pr363_h1r7_{i}.json','x'))
