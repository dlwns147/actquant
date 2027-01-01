"""mk418.py (host): specs of step 418 for hy418.py: step 417's texts; cuts = the WORKING method's (Og: X's planned times and state bytes, heads in GGA+PW's order, mk383.follow; p205: step 417 ran X's own head order). rq418L_0..7 long texts with these cuts, rq418N_0..7 the same with no cut, rq418s smoke
QUESTION  step 417: the re-coded waiting writes make a fifth of the loss of 'every write', the shrink and the loud channel are no cause by size. The rest sits in the matrix, re-coded at every token. By WHAT: (J) its scales are fitted again at every token, so entries no write changed move to another grid and take new error each time; or (S) the rounding of small changes, whatever the grid; or (w) the precision of the write as it comes in
FROZEN 2027-01-02 00:5x before any output. KL summed, ratio to P/1, 8 long texts resampled, simultaneous over A G H R P9 in a set
 J HOLDS: G/1 / P/1 <= .70 with its upper end below 1 with cuts AND <= .70 without. Then the code H (or G if H is not lower) is compared with published work and goes to ANSWERS (counters and the three tasks), no claim before. J OUT: G / P >= .90 in both sets
 w HOLDS: R / A <= .80 with upper end below 1 in either set; OUT if >= .90 in both
 both out = S: what is lost is the small change itself; that is the published problem (BDR, stochastic rounding, block flush), and contribution 2 has no cause of its own here: told so, next round
Forecast (lead): G .65 without cuts, .85 with; H .5, .75; R / A .97"""
import json,sys,numpy as np,mkw322 as W,mk179 as K9
src=open('mk383.py').read();ns=dict(np=np,K9=K9,W=W,O=W.gga_queue(),by=lambda v:sum(K9.c(int(x)) for x in v));exec(src[src.index('def follow('):src.index("for c in('u50'")],ns)
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';A=['exact']+[c+'/1' for c in 'PAGHR']+['P/9']
for a,b in [('rq417s','rq418s')]+[(f'rq417L_{i}',f'rq418L_{i}') for i in range(8)]+[(f'rq417N_{i}',f'rq418N_{i}') for i in range(8)]:
    J=json.load(open(P+a+'.json'));J.update(arms=A,rule='mk418.py');x=J['rows'][0]
    if b[5]=='L':
        t,d=ns['follow'](x['tab']);x['tab']=t;x['cuts']=[[n,e['m']] for n,e in t if e.get('m')];s=np.full(768,8)
        for n,e in x['cuts']:
            for v,h in e: assert (s[h]>v).all();s[h]=v
        print(b,'freed bytes at other heads than X %.2f'%d,'cuts',len(x['cuts']),'end mean width %.2f'%s.mean())
    json.dump(J,open(P+b+'.json','x'))
