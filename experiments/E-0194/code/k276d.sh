#!/bin/bash
# k276d.sh JOB.. (through gs14b.sh GPU k276d.sh JOB; step 276d): k276.sh (read when it starts, not edited) on refill276d.py. Never replaces or removes a file
#  d276x d276n d276f d276a   smoke of arm X | N | G | A as s276x: present engine (E276=0) against state276d.py, tokens, records and crc32 of every head and KV unit -> 'd276x SMOKE PASS'. Again: d276x2, d276x3 ..
#  SPEC_276d                 accuracy spec with the account of memory by owner at the slice start and at the peak ([mem276] lines, OUT.mem276.txt); no speed from it
#  SPEC_276e                 accuracy spec, plain: memory and speed
#  K276_DRY=1                prints the functions; K276D_DRY=1 the script made from k276.sh
C=$(cd "$(dirname "$0")" && pwd); t=$(python3 - "$C/k276.sh" <<'P'
import sys
s=open(sys.argv[1]).read()
for a,b,n in (('/refill276.py','/refill276d.py',3),('go183.py refill276.py','go183.py refill276d.py',1),(' s276[xnfa]|s276[xnfa][0-9])',' d276[xnfa]|d276[xnfa][0-9])',1),(' *_276) q=${j%_276};',' *_276[de]) q=${j%_276?}; unset MEM276; [ ${j: -1} = d ] && export MEM276=1;',1),
              ('grep "^\\[state276\\]"','grep "^\\[state276\\]\\|^\\[mem276\\]"',2),('ran() { ','ran() { grep -q "^\\[state276\\] 276d:" logs/$1.log || { echo "$1: state276d did not run"; return 1; }; ',1)):
    if s.count(a)!=n: sys.exit(f'k276d: k276.sh has changed: {a!r} {s.count(a)} x')
    s=s.replace(a,b)
print(s)
P
) || exit 2
[ "${K276D_DRY:-}" = 1 ] && { printf '%s\n' "$t"; exit; }
eval "$t"
