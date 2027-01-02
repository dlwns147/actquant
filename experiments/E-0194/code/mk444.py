"""mk444.py [write] (host; PREPARED 2027-01-02 19:3x for round i61, not decided yet). Every write on 98 heads, once in 9 on the other 670: 8K maths + puzzles .50, 200 items x 4 draws, k443.sh, 100 slots
 Cn / Cm  every write on the 98 structure heads (seeds of Of = Og / of Oi = Ov)      Kn / Km  every write on their 98 controls (mk443.py)
Same table, KV, cap, seeds as Og, Ov (every write) and Of, Oi (once in 9), which are on file"""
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
