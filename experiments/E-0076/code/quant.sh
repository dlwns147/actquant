#!/bin/bash
# quant.sh <arm> <gpu>: arm = w{2,3}-{awqclip,ar}[-g32]
arm=$1; b=${arm:1:1}; g=128; [[ $arm == *-g32 ]] && g=32
O="--bits $b --group $g --model \$M4B --outdir \$QROOT/$arm --meta results/qweights/$arm.json"
case $arm in *awqclip*) C="python code/awqclip76.py $O";; *-ar*) C="\$ARPY code/ar76.py $O";; esac
bash "$(dirname "$0")"/step.sh E-0076-quant-$arm $2 "$C"
