#!/bin/bash
# run186g.sh = 8 bit, fine grid (parts gLO-HI), else as run186f.sh = run186e.sh with replay186b.py; run186e.sh = run186.sh for the wider grid at 2 and 3 bit (parts eLO-HI): the 2-bit law on file already has a = -.047, so x > 0 (less forgetting than the codec makes) must be on the grid too
# run186.sh PART..: replay186b.py on ONE GPU (gs14p.sh prefix f186_ or kjob) -> E-0191/out/f/f186_PART.npz.  smoke = text 0, T 256, few variants | cLO-HI = texts LO:HI, whole setting
set -u; A=/SSD/actquant_rloop; C=$A/work/rloop/experiments/E-0194/code; cd $A/E-0191 || exit 2; mkdir -p out/f logs; rc=0; nvidia-smi -L | head -1
export PYTHONPATH=$C:${PYTHONPATH:-} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 KVC=OURS KREF=4
for j in "$@"; do n=f186_$j L=logs/f_f186_$j.log
 case $j in smoke) lo=0 hi=1; export T=256 ND=2 WX=2,8 XX=0,-1e-2;; e*-*) x=${j#g}; lo=${x%-*} hi=${x#*-}; export WX=8 XX=0,-1e-4,-3e-4,-1e-3,-3e-3,-1e-2;; p*) lo=0 hi=1; export T=2048 ND=1 WX=2,3,4,6,8 XX=0;; *) echo "bad $j"; exit 2;; esac
 python -u $C/replay186b.py out/f/$n.npz r104_0,r104_1 E $lo $hi > $L 2>&1 && { grep '^texts\|^[0-9]' $L | cut -c1-900; echo "$n ok"; } || { tail -n 15 $L | cut -c1-600; echo "$n FAIL"; rc=1; continue; }
 [[ $j != p* ]] || python -u $C/replay186b.py check out/f/$n.npz out/f/p164h_s0_0-1_b1.npz || rc=1; done; exit $rc
