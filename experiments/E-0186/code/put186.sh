#!/bin/bash
# put186.sh FILE... : copy E-0186/code files to gs14 /SSD/actquant_rloop/e186/work/code (= /work/code in container aqrl_e186)
for f in "$@"; do cat "$f" | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "mkdir -p /SSD/actquant_rloop/e186/work/${D:-code} && cat > /SSD/actquant_rloop/e186/work/${D:-code}/$(basename $f)"; done
