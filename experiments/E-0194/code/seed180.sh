#!/bin/bash
# seed180.sh [TAR] (inside the container): one Triton cache for all cards and drivers. Each run used its own folder a card, driver and plan, so every first run on a card compiled the same kernels again: 4 to 8 min of card time a run (seen 12-28 04:32). Entries are named by the hash of source, options and card type and are put in place by rename, so sharing is safe
#  TAR: unpack a saved union first (Slurm node). Existing folders get hard links, missing ones become links to the union
U=/tmp/triton_all; mkdir -p $U; [ -n "${1:-}" ] && tar xf "$1" -C $U
for d in /tmp/triton_179_joint179* /tmp/triton_179k_joint179* /tmp/triton_180_joint179* /tmp/triton_180; do [ -d $d ] && [ ! -L $d ] && cp -rln $d/. $U/ 2>/dev/null; done
for x in 179 179k 180; do for y in joint179_U8 joint179p_U8 joint179w_U8 joint179u_HX1017 joint179u_U8 $(for c in a b c; do for r in 50 60 70; do echo joint179f_G79$c$r; done; done); do for g in 0 1 2 3 4 5 6 7; do
 t=/tmp/triton_${x}_${y}_$g; if [ -L $t ]; then :; elif [ -d $t ]; then cp -rln $U/. $t/ 2>/dev/null; else ln -s $U $t; fi; done; done; done; echo "seed180: $(ls $U | wc -l) entries, $(ls -d /tmp/triton_1*_joint179* | wc -l) folders"
