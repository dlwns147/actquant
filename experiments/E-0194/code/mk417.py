"""mk417.py (host): specs of step 417 (round i41) for hy417.py: the texts and cuts of step 410. rq417L_0..7 = 8 long texts under the real .50 cuts (verdict), rq417_0..7 = 8 short ones (beside), rq417N_0..7 = the long ones with NO cut, rq417s = smoke
QUESTION  the state coded at every write costs content before and while widths fall. WHICH part of that rule makes the loss, and by what: (W) the eight waiting writes re-coded though nothing new came in, (M) the matrix re-coded; (F, Claude) the rounding acts as a shrink of the state = extra forgetting, (C) the one loud value channel
FROZEN 2027-01-02 before any output. KL summed over texts and tokens, ratio to P/1, texts resampled, simultaneous over the contrasts of a set
 W HOLDS while widths fall: A/1 / P/1 <= .70 with its upper end below 1 on the 8 long texts, same direction on the short ones -> the rule A goes to ANSWERS (Og with it: three tasks at .50, and counters), after the prior check. A/1 / P/1 >= .90: W is not the cause, the re-rounded matrix is; no run of A in answers. Between: told as open, answers only if the nothing-cut set also stands <= .70
 F ENDS if the median over heads of the shrink <E, S> / |S|^2 differs between P/1 and P/9 by less than .005 in every window, no cut; F HOLDS only if the shrink part |<E, S>|^2 / |S|^2 is at least a quarter of |E|^2 in P/1
 C ENDS if the loud channel's share of |E|^2 is the same (+-.05) in P/1 and P/9
 KL credits nothing by itself: A is no method before its answers are read (once in 9: KL .39, main tasks -3.0)
Forecast (lead): A/1 / P/1 .60 with cuts, .50 without; shrink below .003: F ends; C ends"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b,c in [('rq410s','rq417s',1)]+[(f'rq410L_{i}',f'rq417L_{i}',1) for i in range(8)]+[(f'rq410_{i}',f'rq417_{i}',1) for i in range(8)]+[(f'rq410L_{i}',f'rq417N_{i}',0) for i in range(8)]:
    J=json.load(open(P+a+'.json'));J.update(arms=['exact','P/1','A/1','P/9'],rule='mk417.py')
    if not c:
        for r in J['rows']: r['cuts']=[]
    json.dump(J,open(P+b+'.json','x'));print(b,len(J['rows']),J['rows'][0]['rid'],len(J['rows'][0]['gen']),len(J['rows'][0]['cuts']))
