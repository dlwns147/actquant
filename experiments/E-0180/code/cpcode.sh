#!/bin/bash
# sync repo code/ to the cluster asset tree (container /SSD/actquant_rloop/E-0180/code)
A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0180; mkdir -p $A/code $A/out $A/results
cp -r /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0180/code/. $A/code/; rm -rf $A/code/__pycache__
