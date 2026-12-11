#!/bin/bash
# exec_10: the acceptance jobs NOT yet run (submit from experiments/E-0098 after the running x10 jobs end; at most 4 Slurm jobs at once). Then: python3 code/cmp_x10.py
#   a3      : A3 B1 vs Bmax / mv / short / eager on the current code (repacked W4 kernel)
#   s2 | s3 : B1 vs Bmax / mv / short for S2, S3 (reuses results/exec_10/acc/batch_<case>_B1.json if the running job wrote it; first run OOMed at Bmax by the fixed _cur_slice leak)
#   fp      : MF 64 (BF16 KV): batch fp + known fp + known A0 (acceptance 1 and 3 for fp / A0)
#   gdn     : fused GDN kernel (code/gdn98f.py, OFF by default): in-model check vs HF's own function, then U2 and A3 batch with it (results/exec_10/acc_gdn2)
set -u; T='python -u $E98/code/test98f.py'; O='$E98/results/exec_10/acc'
case $1 in
  a3) bash code/sjob.sh E-0098-x10-accA3w rtx "$T batch A3 \$E98/results/exec_10/acc_w4b 1024";;     # A3 on the CURRENT W4 kernel (acc/ A3 ran on the first W4 layout)
  s2) bash code/sjob.sh E-0098-x10-accS2b rtx "$T batch S2 $O 1024";;
  s3) bash code/sjob.sh E-0098-x10-accS3b rtx "$T batch S3 $O 1024";;
  fp) bash code/sjob.sh E-0098-x10-accFP rtx "export E93_MF=64; $T batch fp $O 1024; r1=\$?; $T known fp $O 700; $T known A0 $O 700; r2=\$?; exit \$((r1>r2?r1:r2))";;
  gdn) G='$E98/results/exec_10/acc_gdn2'; bash code/sjob.sh E-0098-x10-gdn2 rtx "export E98F_GDN=1; E98F_GDN_CHECK=1 $T gdn U2 $G 64 && $T batch U2 $G 1024 && $T batch A3 $G 1024";;
  *) echo "a3 | s2 | s3 | fp | gdn"; exit 1;;
esac
