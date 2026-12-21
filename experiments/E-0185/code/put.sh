#!/bin/bash
# put.sh FILE... : copy local E-0185/code files into gs15 aqrl_main /SSD/actquant_rloop/E-0185/code
for f in "$@"; do cat "$f" | ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main bash -c 'mkdir -p /SSD/actquant_rloop/E-0185/${D:-code} && cat > /SSD/actquant_rloop/E-0185/${D:-code}/$(basename $f)'"; done
