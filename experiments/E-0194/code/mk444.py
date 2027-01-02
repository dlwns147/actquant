"""mk444.py [write] (host; step 444, decided in i61, FROZEN 2027-01-02 20:0x before output; step 445 replicated). Every write on 98 heads, once in 9 on the other 670: 8K maths + puzzles .50, 200 items x 4 draws, k443.sh, 100 slots
 Cn / Cm  every write on the 98 structure heads (seeds of Of = Og / of Oi = Ov)      Kn / Km  every write on their 98 controls (mk443.py)
Same table, KV, cap, seeds as Og, Ov (every write) and Of, Oi (once in 9), which are on file
Reading (read444.py): right, four draws a side, 200 items resampled, 95 %; maths + puzzles together
 PASS    (Cn, Cm) - (Kn, Km) >= 3 points with lower end > 0 AND (Cn, Cm) - (Og, Ov) lower end > -3
 DEAD    upper end of (Cn, Cm) - (Kn, Km) < 3
 else OPEN: told with its interval, no more draws
Beside: - (Of, Oi), ended, right among texts both ended, each task. Ending sooner alone is no content claim
THEN  PASS -> the rule from derived quantities, no cut-off by hand, then the same arms with its heads; DEAD -> no write rule a head on maths and puzzles: what once in 9 loses there is not in these heads
The 98 are a hand-set test group, never the method. Forecast (lead): Cn - Kn +3, Cn - Og -3, PASS 30 %"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c,n in(('Ch','C'),('Cc','K')):
    w=set(json.load(open(f'{P}q179kr6{c}.json'))['rows'][0]['meta']['wf']);assert len(w)==98;W=sorted(set(range(768))-w)
    for src,z in(('Of','n'),('Oi','m')):
        for p in '01':
            D=json.load(open(f'{P}q179u50{src}{p}.json'));assert len(D['rows'])==200;a=n+z
            for y in D['rows']: assert y['rid'].count('79u50'+src)==1 and y['meta']['wr']=='fill';y['rid']=y['rid'].replace('79u50'+src,'79u50'+a);y['meta'].update(wr='mix',wf=W,arm='d79u50'+a,label='step444',by='step 444: every write on 98 heads of '+c)
            print(a+p,len(W),D['rows'][0]['rid'],D['rows'][0]['seed'])
            if 'write' in sys.argv: json.dump(D,open(f'{P}q179u50{a}{p}.json','x'))
