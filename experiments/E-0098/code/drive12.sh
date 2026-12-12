#!/bin/bash
# exec_12 queue driver (started with kit.sh bg, time-limited): wait until the profile jobs (Slurm 1761514-1761516) have left the queue
# (brief: <= 3 RTXPro6000 jobs at once), then submit the three acceptance chains (code/accept12.sh, 8 items x 1,024) and exit.
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0098; cd $X
while [ -n "$(squeue -h -j 1761514,1761515,1761516 -o %i 2>/dev/null)" ]; do sleep 120; done
echo "profile jobs left the queue $(date -Is)"
O='$E98/results/exec_12/acc'
bash code/sjob.sh E-0098-x12-accA rtx "bash \$E98/code/accept12.sh $O 1024 U2 A3 U3"
bash code/sjob.sh E-0098-x12-accB rtx "bash \$E98/code/accept12.sh $O 1024 U4 Sb"
bash code/sjob.sh E-0098-x12-accC rtx "bash \$E98/code/accept12.sh $O 1024 S2 S3"
