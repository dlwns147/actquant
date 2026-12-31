"""mk353.py (host): step 353, the prompt read with EXACT K and V as KIVI does (kivi353.py), against the same specs with the prompt read on coded KV in pieces of 128 (every Qwen arm since step 179; user 12-31 16:0x). Specs = copies with new names only: same items, prompts, seeds, caps, tables, stops.
 q179kp1G = q179kd1G (present method, 100 counters, .50) | q179kp1H = q179kd1H (best rival there) | q179p60G0, 1 = q179a60G0, 1 (GGA+PW fixed split, KV 2 bit, N4 .60, 200 items x 2 seeds)
FROZEN 12-31 16:2x before output. New minus old, paired by text, bootstrap 95 %, one sample each (two free samples of one arm differ too, so small sizes are not seen):
 (1) lead: (G - H) new against old; a change of >= 1.5 points of right lines with the interval off 0 = the tables of G against PM-KVQ are measured again; else they stand with the limit told.
 (2) static: >= +3.0 points right with the interval above 0 = every static row (G, S at all caps) is measured again before a word about their gap; else stands likewise.
 Whatever comes out, new answer arms read the prompt as KIVI does (the user's rule: one KV code, their KIVI, in all arms)."""
import json
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for a,b in(('kd1G','kp1G'),('kd1H','kp1H'),('a60G0','p60G0'),('a60G1','p60G1')):
    J=json.load(open(P+f'q179{a}.json'));u,v='79'+a[:4 if a[0]=='k' else 3],'79'+b[:4 if b[0]=='k' else 3]
    for r in J['rows']: assert r['rid'].count(u)==1,r['rid'];r['rid']=r['rid'].replace(u,v);r['meta'].update(label='step353',arm='d79'+(b if b[0]=='k' else b[:4]))
    json.dump(J,open(P+f'q179{b}.json','x'));print(b,len(J['rows']),J['driver'],J['rows'][0]['rid'],J['rows'][0]['meta']['arm'])
