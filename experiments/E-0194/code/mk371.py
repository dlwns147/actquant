"""mk371.py (host): specs of step 371, arm O plain (joint371.py; p180 point 1): arm O of step 370 with the state codec of the PM-KVQ rivals. Every field of a row = O's but rid, label, arm; head = O's but the driver
 q179kr1Op, q179kr6Op   100 counter texts at .50 and .60, from q179kr1O, q179kr6O; k371.sh
 q179xs1Op, q179xf1Op   parity: the 3 rows of q179xf1O cut to 2,560 new tokens (tables to that end; all four lower widths are entered from 1,536 tokens on), old cuts (E346_OLD=1) and grouped cuts, by t371.sh. walk() of verify179.py reads the cut tables: never over the cap
Written with open 'x': an existing spec is never replaced"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';NEW=2560
def make(a,b,cut=None):
    J=json.load(open(P+f'q179{a}.json'));import joint371;assert J['driver']=='joint199' and J['cmp']=='U8o' and J['mid']==joint371.MID;J['driver']='joint371'
    for r in J['rows']:
        assert r['rid'].count('79'+a)==1;r['rid']=r['rid'].replace('79'+a,'79'+b);r['meta'].update(label='step371',arm='d79'+b)
        if cut: p=len(r['prompt_ids']);r['n_end']=cut;r['meta'].update(last=p+cut,tab=[e for e in r['meta']['tab'] if e[0]<p+cut])
    return J
def check(b,J):
    import verify179 as V
    for r in J['rows']: p=len(r['prompt_ids']);w=V.walk(r['meta']['tab'],p,p+r['n_end'],r['meta']['M'],every=False);assert all(v[0]<=r['meta']['M'] for v in w.values()) and {x for _,e in r['meta']['tab'] for x,_ in e.get('m',[])}=={2,3,4,6},b
    print(b,len(J['rows']),J['driver'],J['rows'][0]['rid'],'tokens reached by the tables',max(w),'of',p+r['n_end'])
if __name__=='__main__':
    S=[(b,make(a,b,c)) for a,b,c in(('kr1O','kr1Op',None),('kr6O','kr6Op',None),('xf1O','xs1Op',NEW),('xf1O','xf1Op',NEW))]
    for b,J in S: check(b,J)
    for b,J in S: json.dump(J,open(P+f'q179{b}.json','x'))
    print('written',[f'q179{b}' for b,_ in S])
