#!/bin/bash
# run a script inside aqrl_main on gs15:   rr.sh 'bash commands'
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 "docker exec aqrl_main bash -c '$1'"
