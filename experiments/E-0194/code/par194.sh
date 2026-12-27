#!/bin/bash
# par194.sh RUN.sh SPEC...: specs side by side on one big GPU (96 GB holds three of 31 GiB), 60 s apart; rc 1 if any fails. A script, because 'a & b' inside sjobcmd194's CMD takes the environment set-up into the background (r2139 lost parts 15, 16)
H=$(cd "$(dirname "$0")" && pwd); r=$1; shift; p=(); rc=0; [ "${E170_DM:-}" = 1 ] || { echo "no environment"; exit 2; }
for s in "$@"; do bash $H/$r "$s" & p+=($!); sleep 60; done; for q in "${p[@]}"; do wait $q || rc=1; done; exit $rc
