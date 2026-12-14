#!/bin/bash
# push fast128 code to gs15 (run from experiments/E-0128)
tar -C . --exclude=__pycache__ -cf - code/fast128.py code/fq128loop.py code/dev_p2.sh code/dev2_p2.sh code/dev3_p2.sh code/tok_p2.sh code/cmp8_p2.sh code/cmp8b_p2.sh code/kvonly_p2.sh code/seg_p2.sh code/fid_p2.sh code/tok128.py code/ana_p2.py code/mkplans_p2.py 2>/dev/null | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "tar -C /SSD/actquant_rloop/E-0128 -xf -"
