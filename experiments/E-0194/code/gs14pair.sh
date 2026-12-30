#!/bin/bash
# gs14pair.sh GPU "SCRIPT SPEC.." "SCRIPT SPEC.." ..: gs14c.sh for every group AT THE SAME TIME on one card (hybrid replays are one text at a time: the card is 30 % busy, the Python thread is the limit); the groups' memory must fit together (peaks in the logs)
G=$1; shift; r=0; P=(); for a in "$@"; do bash $(dirname $0)/gs14c.sh $G $a & P+=($!); done; for p in "${P[@]}"; do wait $p || r=1; done; exit $r
