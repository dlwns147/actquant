#!/bin/bash
# get.sh REMOTEPATH LOCALFILE : copy a file out of the gs15 container
ssh -n -F /login2-data/leesangjun/.ssh/origin.conf gs02-gs15 "docker exec aqrl_main cat $1" > "$2"
