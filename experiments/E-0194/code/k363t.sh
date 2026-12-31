#!/bin/bash
# k363t.sh SCRIPT SPEC.. (container): SCRIPT on every SPEC side by side on ONE card (a step-by-step replay keeps a card about 69 % busy alone: 12-31 19:03); fails if one fails
d=$(dirname $0); s=$1; shift; p=(); for x; do bash $d/$s $x & p+=($!); done; rc=0; for q in "${p[@]}"; do wait $q || rc=1; done; exit $rc
