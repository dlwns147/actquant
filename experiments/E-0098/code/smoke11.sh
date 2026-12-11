#!/bin/bash
# exec_11 in-model smoke (gs15, one GPU): oracle check on 1 item x 64 tokens (S3, S2, Sb), then a short speed probe (B 256 x 128 tokens) for S3, S2, Sb.
T="python -u $E98C/test98g.py"; O=/SSD/actquant_rloop/E-0098/x11/smoke; rc=0
for c in S3 S2 Sb; do E98G_KNOWN_ITEMS=1 $T known $c $O 64 || rc=1; done
for c in S3 S2 Sb; do $T speed $c $O 128 || rc=1; done
exit $rc
