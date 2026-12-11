#!/bin/bash
# exec_11 acceptance chain (gs15 aqrl_main, ONE GPU, sequential; launched by: bash code/x11.sh run <run_id> <gpu> 'bash $E98C/accept11.sh <parts>').
# parts (in order given):
#   known  : S3, S2, Sb: stored state == codec oracle at every decode step (2 items x 700 tokens, check=True)
#   s3 s2 sb: test98g batch (B1, Bmax, mv, short, eager; 8 items x 1,024 tokens) for the fast store
#   fp     : exec_10 open test: MF 64: batch fp + known fp + known A0 (test98f)
#   a3     : exec_10 open test: A3 batch on the repacked W4 kernel (test98f)
#   gdn    : exec_10 open test: fused GDN (E98F_GDN=1): in-model check vs HF, then U2 and A3 batch with it (test98f)
# Outputs: /SSD/actquant_rloop/E-0098/x11/acc*/ (pulled to results/exec_11/gs15/ by code/x11.sh pull). Exit code = worst part.
T11="python -u $E98C/test98g.py"; T10="python -u $E98C/test98f.py"; O=/SSD/actquant_rloop/E-0098/x11; rc=0
for p in "$@"; do
  echo "PART $p $(date +%s)"
  case $p in
    known) for c in S3 S2 Sb; do $T11 known $c $O/acc_known 700 || rc=1; done;;
    s3) $T11 batch S3 $O/acc 1024 || rc=1;;
    s2) $T11 batch S2 $O/acc 1024 || rc=1;;
    sb) $T11 batch Sb $O/acc 1024 || rc=1;;
    fp) E93_MF=64 $T10 batch fp $O/acc_fp 1024 || rc=1; E93_MF=64 $T10 known fp $O/acc_fp 700 || rc=1; E93_MF=64 $T10 known A0 $O/acc_fp 700 || rc=1;;
    a3) $T10 batch A3 $O/acc_a3 1024 || rc=1;;
    gdn) E98F_GDN=1 E98F_GDN_CHECK=1 $T10 gdn U2 $O/acc_gdn 64 || rc=1; E98F_GDN=1 $T10 batch U2 $O/acc_gdn 1024 || rc=1; E98F_GDN=1 $T10 batch A3 $O/acc_gdn 1024 || rc=1;;
    *) echo "unknown part $p"; rc=1;;
  esac
  echo "PART_END $p $(date +%s) rc_so_far $rc"
done
exit $rc
