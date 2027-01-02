"""mk443u.py Gs|Gr|Ch|Cc [write] (host; step 443, second stage, written 2027-01-02 18:5x before any answer of the first). The head set that passed on the counters, on 8K maths + puzzles .50: 200 items x 4 draws
Specs of once in 9 (Of0, Of1, Oi0, Oi1: the method's table, cap, seeds), rule 'mix' with the same heads; arms Ma (seeds of Of = Og), Mb (seeds of Oi = Ov). k443.sh, 100 slots
Reading: right, arm - (Og, Ov), paired by item, 95 %: NOT WORSE if the lower end is above -3 points; LOSES if the upper end is below 0; else told with its interval, and no claim on maths and puzzles. Beside: arm - (Of, Oi); ended; right among texts both ended"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';a=sys.argv[1];W=json.load(open(f'{P}q179kr6{a}.json'))['rows'][0]['meta']['wf']
for src,new in(('Of','Ma'),('Oi','Mb')):
    for p in '01':
        D=json.load(open(f'{P}q179u50{src}{p}.json'));assert len(D['rows'])==200
        for y in D['rows']: assert y['rid'].count('79u50'+src)==1 and y['meta']['wr']=='fill';y['rid']=y['rid'].replace('79u50'+src,'79u50'+new);y['meta'].update(wr='mix',wf=W,arm='d79u50'+new,label='step443u',by='step 443, second stage: heads once in 9 as '+a)
        print(new+p,len(W),D['rows'][0]['rid'],D['rows'][0]['seed'])
        if 'write' in sys.argv[2:]: json.dump(D,open(f'{P}q179u50{new}{p}.json','x'))
