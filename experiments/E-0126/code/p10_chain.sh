#!/bin/bash
# E-0126 p10 chain (gs15 GPU 7, one job): SP oracle (ag.sh), then serving: K3-LS20 (L* 6,392 = cap 96 MB, 11,245 = cap 128 MB), K3S20 baseline, S20 + SP; second repeats of LS.
E="E126_ATTC=1 E98T_MARGIN=4"
bash $E126C/ag.sh S20 p10sp "E126_SP=1 E126_SPNW=8" 128 2048
bash $E126C/b6.sh p10s1_K3LS96 K3S20 auto_max 2048 $E E126_LS=6392
bash $E126C/b6.sh p10s1_K3LS128 K3S20 auto_max 2048 $E E126_LS=11245
bash $E126C/b6.sh p10s1_K3S20 K3S20 auto_max 2048 $E
bash $E126C/b6.sh p10s1_S20sp S20 auto_max 2048 $E E126_SP=1 E126_SPNW=8
bash $E126C/b6.sh p10s2_K3LS96 K3S20 auto_max 2048 $E E126_LS=6392
bash $E126C/b6.sh p10s2_K3LS128 K3S20 auto_max 2048 $E E126_LS=11245
