#!/bin/bash
# run146u.sh SPEC...: run146.sh with all layers coded together, as the accuracy run did (P146_UNIT=8)
export P146_UNIT=8; exec bash "$(dirname "$0")/run146.sh" "$@"
