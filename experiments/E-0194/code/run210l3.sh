#!/bin/bash
# run210l2.sh s210l: run210l.sh beside the kernel test (its gate t210on is checked before any use: test210.sh s179t asks for it)
C=$(cd "$(dirname "$0")" && pwd); export E170_DM=1; bash $C/run210lf.sh s210l && touch /SSD/actquant_rloop/E-0194/b/.t210/s210l && echo "s210l: PASS"
