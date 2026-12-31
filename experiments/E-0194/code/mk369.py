"""mk369.py (host): step 369, round i27 (12-31 21:3x). Is G's lead on the interleaved counters the CHOICE of cuts or the WRITE RULE? G folds the state once in 9 writes, the four PM-KVQ rivals round at every write as published (question 4, theirs to answer, asks for the rivals under G's rule). Here the other way round, nothing of the rivals touched: our own arm X, the arm of the main table, rounds at EVERY write like them.
 q179kr1X = q179kd1X (.50), q179kr6X = q179kd6X (.60): same 100 texts, prompts, seeds, caps as r4459 to r4471, prompt exact, k365.sh
FROZEN before any output; read369.py = read355.py with X in G's place. Paired by text, four rivals at once (98.75 %), M = 2.0 lines of 100:
 (1) X - best rival >= 2.0 and the interval above 0, all lines, at a cap = the choice of cuts carries content there at one write rule. At both caps: told as shown; at one: told for that cap only.
 (2) else: the content lead of G is not shown to be the allocation's; no content lead is claimed on Qwen until question 4 is answered.
 (3) G - X, same allocation family, other write rule: the size of the write rule (prices differ too), told with its interval, lines both wrote beside it.
Left unequal and told: X carries the write correction (b, c), the rivals none; on the main tasks it gave +2.25 [0.0, 4.5] over six cells (step 201). If (1) holds by less than 2.3, the arm without it (O) is owed before (1) is said.
Forecast (lead): X - best +1 to +3 at .50, 0 to +2 at .60. U = +5.5 (G - I at .50)."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for c in '16':
    a,b=f'kd{c}X',f'kr{c}X';J=json.load(open(P+f'q179{a}.json'));H={r['rid'].split('_')[1]:r for r in json.load(open(P+f'q179kr{c}H.json'))['rows']}
    for r in J['rows']:
        o=H[r['rid'].split('_')[1]];assert r['rid'].count('79'+a)==1 and (r['prompt_ids'],r['seed'],r['n_end'],r['meta']['M'],r['meta']['item'])==(o['prompt_ids'],o['seed'],o['n_end'],o['meta']['M'],o['meta']['item']);r['rid']=r['rid'].replace('79'+a,'79'+b);r['meta'].update(label='step369',arm='d79'+b)
    json.dump(J,open(P+f'q179{b}.json','x'));print(b,len(J['rows']),J['driver'],J['rows'][0]['rid'])
