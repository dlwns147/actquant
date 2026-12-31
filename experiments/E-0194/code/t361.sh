#!/bin/bash
# t361.sh SPEC (container, through gs14c.sh): parity of arm X (joint187) under the exact prompt rule: q179xs* without the fast path, q179xf* with it, 3 slots; cmp357.py on the host
C=$(cd "$(dirname "$0")" && pwd); [[ $1 == q179xs* ]] && export K361_SLOW=1; RF_SLOTS=3 bash $C/k361.sh "$@"
