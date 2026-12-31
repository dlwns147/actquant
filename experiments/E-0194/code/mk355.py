"""mk355.py (host): step 355, the settled comparison on the counters measured again with the prompt run EXACT (KV and state) and coded once at its end in EVERY arm (kivi355.py; user 12-31 16:2x, 16:4x; audit c181 and three agents). Specs = copies with new names only: same 100 texts, prompts (6,655 tokens), seeds, caps, tables, end.
 q179kr1{G,N,A,H,I} = q179kd1* (.50) | q179kr6{G,N,A,H,I} = q179kd6* (.60) | q179r60G0, 1 = q179a60G0, 1 (GGA+PW fixed split, main N4 .60)
FROZEN 12-31 17:0x, before any output and only run after gate355 says PASS. Paired by text, bootstrap, one sample each:
 (1) these rows REPLACE step 340 and 342 in the table whatever they say; lead of G = simultaneous interval over the four rivals, all lines and lines both wrote, as before; if the interval against the best rival holds 0 at a cap: no lead shown there.
 (2) size of the old rule = (G - best rival) new minus old at each cap: told, with the interval.
 (3) static: new - old >= +3.0 with the interval above 0 = the static rows G and S at all caps and lengths are measured again before a word about them; else the main tables' dynamic rows still are (prompts there have 700 to 850 tokens, 5 to 6 roundings), at N4 .50 first.
Not changed here: write rule (G once in 9, rivals every write; question 4) and G's price table (taken with coded prompt KV): told beside the numbers."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b in [(f'kd{c}{x}',f'kr{c}{x}') for c in '16' for x in 'GNAHI']+[('a60G0','r60G0'),('a60G1','r60G1')]:
    J=json.load(open(P+f'q179{a}.json'));k=4 if a[0]=='k' else 3
    for r in J['rows']: assert r['rid'].count('79'+a[:k])==1,r['rid'];r['rid']=r['rid'].replace('79'+a[:k],'79'+b[:k]);r['meta'].update(label='step355',arm='d79'+b[:4])
    json.dump(J,open(P+f'q179{b}.json','x'));print(b,len(J['rows']),J['driver'],J['rows'][0]['rid'],J['rows'][0]['meta']['arm'],J.get('mf'))
