#!/bin/bash
# k317r.sh SPEC: k317e.sh with the fold probe on (layers 0, 7) in a whole replay
export E300_CHK=1; exec bash "$(dirname "$0")/k317e.sh" "$@"
