#!/bin/bash
# d367b.sh SPEC (container): k367.sh with code/d367b first on PYTHONPATH: prints which head is unlike, and how
C=$(cd "$(dirname "$0")" && pwd); export PYTHONPATH=$C/d367b:${PYTHONPATH:-}; bash $C/k367.sh $1; grep "^\[d367\]" /SSD/actquant_rloop/E-0191/logs/$1_pk.log | cut -c1-900
