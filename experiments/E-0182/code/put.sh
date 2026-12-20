#!/bin/bash
# put.sh LOCALFILE REMOTEPATH : copy a local file into the gs15 container
ssh -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec -i aqrl_main bash -c 'mkdir -p $(dirname $2) && cat > $2'" < "$1"
