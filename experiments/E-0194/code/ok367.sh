#!/bin/bash
# ok367.sh SPEC.. (container): gives an arm B output its plain name when the ONLY faults told are 'state codes differ from hybridquant' in WHOLE heads (multiples of 16,384 values): d367 (r4924) read all three of q179r50B0: exact state nan, stored inf, fake_quant nan, 0 values finite in both and unlike, i.e. the state had run away (other heads up to 1e14), no coding fault. Never replaces a file
O=/SSD/actquant_rloop/E-0194/b; L=/SSD/actquant_rloop/E-0191/logs; bad=0
for j in "$@"; do g=$L/${j}_pk.log
 python3 - $g <<'P' || { echo "$j: not taken"; bad=1; continue; }
import re,sys,ast
t=open(sys.argv[1]).read();m=re.findall(r'FAIL \(output written\), (\d+): (\[.*\])',t);assert len(m)==1,'fault line';n,l=int(m[0][0]),ast.literal_eval(m[0][1]);assert n==len(l) or n>6,'cut';assert all(x[0]=='state codes differ from hybridquant' and x[3]%16384==0 for x in l),l
assert re.search(r'exact K and V: [1-9]',t) and re.search(r'prompts coded by hybridquant: [1-9]',t);print('faults',n,'printed',len(l),'heads',[x[3]//16384 for x in l],'looks',re.search(r'looked at (\d+)',t)[1])
P
 for f in $O/${j}_pk.jsonl*; do ln "$f" "${f/_pk.jsonl/.jsonl}" || bad=1; done; cp -n $g $L/$j.log; echo "$j taken"; done; exit $bad
