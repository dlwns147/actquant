"""mk439b.py [write] (host; step 439): the nested-code arms under new names, OaM OnM OaMB OnMB = mk439.py's OaN OnN OaNB OnNB with the code really changed (k439b.sh). Question, reading, bars: mk439.py, unchanged; read439b.py = read439.py with these names. Written 2027-01-02 17:0x before any output of them; of the plain runs nothing but 'complete' was read"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a in('OaN','OnN','OaNB','OnNB'):
    D=json.load(open(f'{P}q179kr1{a}.json'));b=a.replace('N','M') if a[:2]=='Oa' else 'On'+a[2:].replace('N','M')
    for y in D['rows']: y['rid']=y['rid'].replace('79kr1'+a,'79kr1'+b);y['meta'].update(arm='d79kr1'+b,by=y['meta']['by']+' (nest439b)')
    assert all(y['rid'].endswith(b) for y in D['rows']);print(b,D['rows'][0]['rid'],D['rows'][0]['seed'])
    if 'write' in sys.argv: json.dump(D,open(f'{P}q179kr1{b}.json','x'))
