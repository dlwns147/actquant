#!/bin/bash
# sync128.sh: copy experiments/E-0128/code (+ needed E-0121/E-0124/E-0125 code copies) to gs15 /SSD/actquant_rloop/E-0128/code. Run from the project root.
SSH="ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15"
$SSH "mkdir -p /SSD/actquant_rloop/E-0128/code /SSD/actquant_rloop/E-0128/cells /SSD/actquant_rloop/E-0128/logs"
tar -C /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128 -cf - code results/calib128.npz | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "tar -C /SSD/actquant_rloop/E-0128 -xf -"
