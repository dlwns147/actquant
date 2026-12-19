#!/bin/bash
# run a script on gs15 inside aqrl_main: gs.sh <script file>  (reads it, ssh -n not needed: stdin is the script)
ssh -F /login2-data/leesangjun/.ssh/origin.conf -o BatchMode=yes gs02-gs15 'docker exec -i aqrl_main bash -s' < "$1"
