#!/bin/bash
# E-0128 p43: usage p43acc.sh <gpu 5|7> <TAG>. Waits p43/screens.done, then p39run.sh (waits GPU < 100 MiB, runs p12acc.sh).
R=/SSD/actquant_rloop/E-0128; cd $R; [ "$1" = 5 -o "$1" = 7 ] || exit 2
while [ ! -e p43/screens.done ]; do sleep 30; done
bash code/p39run.sh $1 $2
