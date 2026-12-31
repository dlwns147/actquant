#!/bin/bash
# k324hs.sh SPEC: k324h.sh with the injection scan
export SCAN=1; exec bash $(dirname $0)/k324h.sh $1
