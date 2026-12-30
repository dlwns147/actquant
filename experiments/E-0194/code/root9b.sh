#!/bin/bash
# root9b.sh small | weights (login node): the 9B's own tree R = /data-store1/.../E-0194/q9root. Its sub-folders have the names of the 4B's and are mounted OVER them in a 9B job (kjob_9b.sh), so every program of the 4B runs unchanged
# and finds the 9B's file, or none: no 4B constant, price, table or plan can be read by mistake, and nothing of the 4B can be written
#  small    folders, copies of step 155's results (250 MB: laws, constants, plans, read basis, texts), links of the model folder to /tmp/q9m (rebuild9b.py fills it on the node)      weights  the packed W4 linears, 3.7 GB (parked on /login2-data; the 19.3 GB checkpoint is NOT copied)
set -eu; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop; R=$A/E-0194/q9root; Q=$A/E-0194/q9; P=/login2-data/leesangjun/SJ/actquant_rloop_parked/E-0194/q9; O=$A/../../huggingface/Qwen/Qwen3.5-9B; N=q35_9b_w4awqclipstd_bf16
case $1 in
small) mkdir -p $R/E-0191/{specs,out/coef,out/f,logs} $R/E-0194/{b,law,triton,q9/$N} $R/E-0190/out/basis_all $R/models
 cp -rn $Q/{law,coef,plans,rsr,specs,calib,text,export_meta.json,check.json} $R/E-0194/q9/; mkdir -p $R/E-0194/q9/{logs,exact}; cp -n $Q/rsr/rsr_table_all.npz $R/E-0190/out/basis_all/
 for f in $Q/$N/*; do b=$(basename $f); case $b in *.safetensors) [ -L $R/E-0194/q9/$N/$b ] || ln -s /tmp/q9m/$b $R/E-0194/q9/$N/$b;; *) cp -n $f $R/E-0194/q9/$N/;; esac; done
 [ -e $R/models/q35_4b_w4awqclipstd_bf16 ] || ln -s ../E-0194/q9/$N $R/models/q35_4b_w4awqclipstd_bf16; [ -e $R/E-0194/triton/union180.tar ] || ln $A/E-0194/triton/union180.tar $R/E-0194/triton/union180.tar; du -sh $R;;
weights) f=$R/E-0194/q9/w4-awqclipstd-packed.safetensors; [ -f $f ] || { nice cp $P/w4-awqclipstd-packed.safetensors $f.part && mv $f.part $f; }; [ $(stat -c %s $f) = 3730529008 ] && echo "packed W4 there";;
*) exit 2;; esac
