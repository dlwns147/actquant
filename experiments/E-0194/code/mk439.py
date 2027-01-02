"""mk439.py [write] (host; step 439, round i58; FROZEN 2027-01-02 16:4x before output). WHY does lowering a KV unit only when the next token does not fit keep more counter lines than the same steps in two early lots (Oa - On +2.7 [1.1, 4.3], Qwen, .50, 100 texts)?
FOUND 16:33 (ladder439.py, t439): the engine has TWO codes for one width. A row narrowed 4 > 3 > 2 = the top two bits of its 4-bit code read at the cell's middle, squared error .65 of a row written fresh at 2 bit (KIVI min / max, levels on the ends); 3 bit .88. An early cut leaves more rows written fresh, for good
PATH      the gain of waiting is (partly) that code difference: with fresh rows in the narrowed rows' code (nest439.py, same bytes) Oa - On falls
EXPOSURE  it is time at few bits: Oa - On stays
Arms (kr1, specs as Oa and On, 100 slots, driver joint371): Oa, On (draw 1 on file, r5132, r5175); OaB, OnB draw 2 (seed + 500000); OaN, OnN, OaNB, OnNB = the same with the nested fresh code. Within a pair of codes ONE thing differs: the code of KV rows written after the cut of their head. Diagnostic: no arm is the method or a rival
Reading (read439.py): right % of 720 lines, mean of two draws, texts resampled 20,000 x, 95 %. G = Oa - On, GN = OaN - OnN, D = G - GN
 PATH if D's lower end > 0; EXPOSURE if D's interval holds 0 and GN's lower end > 0; else OPEN. Beside: lines both wrote; OnN - On, OaN - Oa (what the code is worth itself), bar 1.9; equal tokens of N and plain arms before the first cut
THEN  PATH -> 'as late as possible' is no law of the memory but of this code; the nested code (published: Downshift 2612.18060) is put to the user as the one KV code of all arms before any claim on WHEN. EXPOSURE -> the code is not it; Claude's shift test (the same cuts 1,024 tokens earlier) and the optimality statement follow
Forecast (lead): D +1.0, OnN - On +1.5, OPEN to PATH"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for s in('Oa','On'):
    for t,o in(('B',500000),('N',0),('NB',500000)):
        D=json.load(open(f'{P}q179kr1{s}.json'));assert D['driver']=='joint371' and len(D['rows'])==100
        for y in D['rows']: assert y['rid'].count('79kr1'+s)==1;y['rid']=y['rid'].replace('79kr1'+s,'79kr1'+s+t);y['seed']+=o;y['meta'].update(arm='d79kr1'+s+t,label='step439',by='step 439: '+s+(', nested fresh KV code' if 'N' in t else '')+(', draw 2' if 'B' in t else ''))
        assert len({y['seed'] for y in D['rows']})==100;print(s+t,len(D['rows']),D['rows'][0]['rid'],D['rows'][0]['seed'])
        if 'write' in sys.argv: json.dump(D,open(f'{P}q179kr1{s}{t}.json','x'))
