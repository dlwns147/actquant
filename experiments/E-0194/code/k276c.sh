#!/bin/bash
# k276c.sh JOB.. (through gs14b.sh GPU k276c.sh JOB; step 276c): k276.sh (read when it starts, not edited) on refill276c.py. Never replaces or removes a file
#  c276x c276n c276f c276a   smoke of arm X | N | G | A as s276x: present engine (E276=0) against state276c.py, tokens, records and crc32 of every head and KV unit -> 'c276x SMOKE PASS'. Again: c276x2, c276x3 ..
#  SPEC_276m                 accuracy spec with the account of memory by owner at the slice start and at the peak ([mem276] lines, OUT.mem276.txt); no speed from it
#  SPEC_276c                 accuracy spec, plain: memory and speed
#  K276_DRY=1                prints the functions; K276C_DRY=1 the script made from k276.sh
C=$(cd "$(dirname "$0")" && pwd); t=$(python3 - "$C/k276.sh" <<'P'
import sys
s=open(sys.argv[1]).read()
for a,b,n in (('/refill276.py','/refill276c.py',3),('go183.py refill276.py','go183.py refill276c.py',1),(' s276[xnfa]|s276[xnfa][0-9])',' c276[xnfa]|c276[xnfa][0-9])',1),(' *_276) q=${j%_276};',' *_276[cm]) q=${j%_276?}; unset MEM276; [ ${j: -1} = m ] && export MEM276=1;',1),
              ('grep "^\\[state276\\]"','grep "^\\[state276\\]\\|^\\[mem276\\]"',2),('ran() { ','ran() { grep -q "^\\[state276\\] 276c:" logs/$1.log || { echo "$1: state276c did not run"; return 1; }; ',1)):
    if s.count(a)!=n: sys.exit(f'k276c: k276.sh has changed: {a!r} {s.count(a)} x')
    s=s.replace(a,b)
print(s)
P
) || exit 2
[ "${K276C_DRY:-}" = 1 ] && { printf '%s\n' "$t"; exit; }
eval "$t"
