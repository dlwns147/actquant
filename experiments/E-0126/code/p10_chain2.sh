#!/bin/bash
# E-0126 p10 chain 2 (after the temp-slice free fix; E98T_MARGIN 18 so that MF fits: MF 416 at margin 4 ran out of memory in the first prefill)
E="E126_ATTC=1 E98T_MARGIN=18"
for r in 1 2; do
bash $E126C/b6.sh p10s3r${r}_K3LS96 K3S20 auto_max 2048 $E E126_LS=6392
bash $E126C/b6.sh p10s3r${r}_K3LS128 K3S20 auto_max 2048 $E E126_LS=11245
done
