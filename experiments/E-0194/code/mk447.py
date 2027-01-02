"""mk447.py (host; step 447, decided in i62): specs rq447L_0..7 (step 418's long texts, 7,500 tokens, the working method's cuts), rq447N_0..7 (no cut), rq447s smoke; program hy447.py
QUESTION  does the one LOUD value channel a head (half of the matrix's squared error, 410 f) carry what coding the state at every write costs
FROZEN 2027-01-02 before any output. KL to the exact state summed over a text, ratio of sums, 8 texts resampled, intervals simultaneous over L C J P9 in a set
 DEAD   in either set: upper end of L/1 / P/1 >= .90, or upper end of L/1 / C/1 >= 1 -> no engine is built, the line ends, next survey
 PASS   else -> the ideal form in answers (counters, then 8K maths + puzzles): KL is no verdict on a state code
BESIDE  J / P (only the loud channel coded: near 1 = it is enough for the loss), P9 / P (.42 and .30 in step 418 b), squared and read errors
Forecast (lead): L / P .80 [.7, .95]: an output sees a channel through the layer's output matrix, where a loud channel may be small; DEAD 60 %"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b in [('rq418s','rq447s')]+[(f'rq418b{c}_{i}',f'rq447{c}_{i}') for c in 'LN' for i in range(8)]:
    J=json.load(open(P+a+'.json'));J.update(arms=['exact']+[c+'/1' for c in 'PLCJ']+['P/9'],rule='mk447.py');print(b,len(J['rows']),{k:v for k,v in J.items() if k!='rows'});json.dump(J,open(P+b+'.json','x'))
