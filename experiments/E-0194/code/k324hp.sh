#!/bin/bash
# k324hp.sh SPEC: k324h.sh with the parity check (text 0)
export PAR=1 SCAN=1; exec bash $(dirname $0)/k324h.sh $1
