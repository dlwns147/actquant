"""mk445.py [write] (host; step 445, round i61). FROZEN 2027-01-02 19:4x before output. IS Ch - Cc REAL? Step 443's two arms on new draws (seed + 500,000), nothing else changed: once in 9 on the 98 structure heads (ChB), on their 98 controls (CcB). Counters .60, 100 texts, 100 slots
Reading (read445.py), right % of 720 lines, texts resampled, 95 %, direction fixed by step 443
 REPLICATES   Ch - Cc on the new draw alone <= -1.9 with its upper end < 0
 GONE         new draw alone: point > -1.0, or lower end > -1.9
 else OPEN    the two draws pooled are told, the line is parked: no third draw
Beside: lines both wrote, pooled draws, slips 'value of another counter'
THEN  REPLICATES -> mk444.py (every write on the 98, once in 9 elsewhere, and its control) on 8K maths + puzzles .50, and the share of a head's read that is written in the last 8 tokens measured on calibration texts (Codex's score): is it higher in the 98 than in the controls
      GONE or OPEN -> no write rule a head; every write stays; a new survey
Forecast (lead): new draw -2, replicates 45 %"""
import json,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a in('Ch','Cc'):
    D=json.load(open(f'{P}q179kr6{a}.json'))
    for y in D['rows']: assert y['rid'].endswith('79kr6'+a);y['rid']+='B';y['seed']+=500000;y['meta'].update(arm='d79kr6'+a+'B',label='step445',by=y['meta']['by']+', new draw')
    print(a+'B',len(D['rows']),D['rows'][0]['rid'],D['rows'][0]['seed'])
    if 'write' in sys.argv: json.dump(D,open(f'{P}q179kr6{a}B.json','x'))
