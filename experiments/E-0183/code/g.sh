#!/bin/bash
# run a command inside aqrl_main on gs15: g.sh '<cmd>'
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec aqrl_main bash -lc $(printf '%q' "$1")"
