"""mk378.py (host; step 378): specs for t378.sh, the parity and speed test of nb378.py. Rows, rids, seeds, tables of their sources; only n_end is cut (tables to that end). t378.sh copies each to NAME_o (without the layer) and NAME_n (with it): the rows are the same, so the outputs can be held against each other with cmp
 q179p8Op   the 3 rows of q179xf1Op (2,560 new tokens, 27 state cuts, all four lower widths)       k371.sh
 q179p8O    the 3 rows of q179xf1O cut to 2,048 new tokens (15 state cuts)                          k365o.sh
 q179p8F    q368k as it is (8 rows, PM-KVQ on the 5-bit state, KV lowered to 3 and 2 bit)            k368.sh
 q179t8Op   the first 100 rows of q179r60Op0 cut to 2,304 new tokens: at 1,500 no row has a state cut yet (first cut 1,748 tokens after the prompt), and the cuts are what is to be timed      k371.sh, 100 slots
Written with open 'x': an existing spec is never replaced"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b,cut,n in(('q179xf1Op','q179p8Op',None,None),('q179xf1O','q179p8O',2048,None),('q368k','q179p8F',None,None),('q179r60Op0','q179t8Op',2304,100)):
    J=json.load(open(P+a+'.json'));J['rows']=J['rows'][:n]
    for r in J['rows']:
        p=len(r['prompt_ids']);m=r['meta']
        if cut: assert r['n_end']>cut;r['n_end']=cut;m.update(last=p+cut,tab=[e for e in m['tab'] if e[0]<p+cut])
    json.dump(J,open(P+b+'.json','x'));print(b,J['driver'],len(J['rows']),'rows, new tokens at most',max(r['n_end'] for r in J['rows']),'state cuts',sum(1 for r in J['rows'] for e in r['meta'].get('tab',[]) if e[1].get('m')))
