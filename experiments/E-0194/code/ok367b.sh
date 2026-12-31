#!/bin/bash
# ok367b.sh SPEC.. = ok367.sh, and 'stored blocks' faults (KV pages) too when every text that ended by full memory is DEAD (its last 64 or more tokens all id 19 = what the sampler gives on nan logits), every printed slot is one of them, and none of them stopped. ok367.sh SPEC.. (container): gives an arm B output its plain name when the ONLY faults told are 'state codes differ from hybridquant' in WHOLE heads (multiples of 16,384 values): d367 (r4924) read all three of q179r50B0: exact state nan, stored inf, fake_quant nan, 0 values finite in both and unlike, i.e. the state had run away (other heads up to 1e14), no coding fault. Never replaces a file
O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0
for j in "$@"; do g=$L/${j}_pk.log
 python3 - $g <<'P' || { echo "$j: not taken"; bad=1; continue; }
import re,sys,ast
t=open(sys.argv[1]).read();m=re.findall(r'FAIL \(output written\), (\d+): (\[.*\])',t);assert len(m)==1,'fault line';n,l=int(m[0][0]),ast.literal_eval(m[0][1]);assert n==len(l) or n>6,'cut';assert all(x[0]=='stored blocks' or x[0]=='state codes differ from hybridquant' and x[3]%16384==0 for x in l),l
if any(x[0]=='stored blocks' for x in l):
    import json;O={r['rid']:r for r in map(json.loads,open(sys.argv[1].replace('E-0191/logs','E-0194/b').replace('.log','.jsonl')))};full=dict(re.findall(r'row (\d+) (\S+): memory full',t));dead=lambda r:not r['stopped'] and len(r['gen'])>64 and set(r['gen'][-64:])=={19}
    assert all(str(x[1]) in full and dead(O[full[str(x[1])]]) for x in l if x[0]=='stored blocks'),'a live text';print('texts dead (nan)',sum(map(dead,O.values())),'ended by full memory',len(re.findall('memory full',t)))
assert re.search(r'exact K and V: [1-9]',t) and re.search(r'prompts coded by hybridquant: [1-9]',t);print('faults',n,'printed',len(l),'heads',[x[3]//16384 for x in l if x[0][:5]=='state'],'looks',re.search(r'looked at (\d+)',t)[1])
P
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $g $L/$j.log; echo "$j taken"; done; exit $bad
