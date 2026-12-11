#!/bin/bash
# Runs INSIDE the container. Packed-KV generation paths of the 400-item rows (arm pick, arm pg), 2 items, cap 256 -> results/smoke/slurm_rtx_rows/ ; compared with the first 256 tokens of E-0097's finished gs15 rows.
O=$E98/results/smoke/slurm_rtx_rows; P=$E97/results/picks
python -u $E98/code/run97m.py --arm pick --pick $P/Tc_4_knap_long.json --name Tc_4_knap_long --out $O --sel smoke --nitems 2 --cap 256 --B 2 || exit $?
python -u $E98/code/run97m.py --arm pg --pick $P/Tc_6_progressive.json --name Tc_6_progressive --out $O --sel smoke --nitems 2 --cap 256 --B 2
