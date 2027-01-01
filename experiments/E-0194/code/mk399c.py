"""mk399c.py (host; step 399 c, partner p192): arm Og of step 399 again at 60 slots (k399.sh) as Ot and Oz ran; at 100 slots it parts from them before any cut on 36 (.50) and 73 (.60) of 100 texts, so Ot - Og and Oz - Og mixed the batch arithmetic with the lowering. Spec = Og's, only the arm name differs (Og6)
Reading, frozen 2027-01-01 before output: read399c.py = read399.py with Og6 for Og; bar 1.9 as before; equal tokens before the first cut (Og6, Ot, Oz) on all texts is checked first, else told"""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c in('kr1','kr6'):
    D=json.load(open(f'{P}q179{c}Og.json'))
    for y in D['rows']: assert y['rid'].count('79'+c+'Og')==1;y['rid']=y['rid'].replace('79'+c+'Og','79'+c+'Og6');y['meta'].update(arm='d79'+c+'Og6',label='step399c',by='step 399 c: Og at 60 slots')
    json.dump(D,open(f'{P}q179{c}Og6.json','x'));print(c,len(D['rows']),D['driver'])
