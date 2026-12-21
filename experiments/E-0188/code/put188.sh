#!/bin/bash
# put188.sh FILE... : copy E-0188 files to gs14 /SSD/actquant_rloop/e185/assets/E-0188/${D:-code} (= /SSD/actquant_rloop/E-0188/... in container aqrl_e188)
for f in "$@"; do cat "$f" | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs14 "mkdir -p /SSD/actquant_rloop/e185/assets/E-0188/${D:-code} && cat > /SSD/actquant_rloop/e185/assets/E-0188/${D:-code}/$(basename $f)"; done
