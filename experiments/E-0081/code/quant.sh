#!/bin/bash
# quant.sh <gpu>: E-0076's awqclip76.py unchanged, 4 bits, group 128 (E-0076's W3 / W2 command with --bits 4).
bash "$(dirname "$0")"/step.sh E-0081-quant-w4-awqclip $1 "python code/awqclip76.py --bits 4 --group 128 --model \$M4B --outdir \$QROOT/w4-awqclip --meta results/qweights/w4-awqclip.json"
