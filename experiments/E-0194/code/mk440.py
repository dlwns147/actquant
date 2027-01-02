"""mk440.py [write] (host; step 440; the branch PATH of round i58). FROZEN 2027-01-02 17:3x before output. Step 439: more than half of the gain of waiting is the engine's second, worse code for KV rows written fresh at 3 and 2 bit. PM-KVQ cuts all KV early, so it holds more such rows than the method: HOW MUCH OF THE METHOD'S CONTENT LEAD on the counters (.50, Qwen: +3.55 [1.64, 5.45] over PM-KVQ on @5, +3.47 over @6, +5.19 over 8 bit, +7.91 over @4; one draw) STANDS with one code a width in every arm?
Arms kr1 OgM HM IM NM AM = Og H I N A with nest439b.py; same specs, seeds, 100 slots; nothing else differs. Diagnostic: the KV code of all arms is the user's choice, asked beside it
Reading (read440.py), right % of 720 lines, texts resampled: lead L = OgM - rival M, and its loss D = (Og - rival) - L
 STANDS over a rival if L >= 1.9 with the 98.75 % lower end > 0; GONE if the 95 % upper end < 1.9; else OPEN. Told by the weakest of the four. Forecast (lead): over H +2.0, OPEN"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a in('Og','H','I','N','A'):
    D=json.load(open(f'{P}q179kr1{a}.json'));b=a+'M'
    for y in D['rows']: assert y['rid'].endswith('79kr1'+a);y['rid']+='M';y['meta'].update(arm='d79kr1'+b,label='step440',by='step 440: '+a+', nested fresh KV code')
    print(b,len(D['rows']),D['driver'],D['rows'][0]['rid'])
    if 'write' in sys.argv: json.dump(D,open(f'{P}q179kr1{b}.json','x'))
