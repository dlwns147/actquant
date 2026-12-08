#!/bin/bash
# push.sh <E> — retired by E-0052 rev 1 (D-041 / D-042): runs in aqrl_main read code and inputs from gs15's own /NAS
# (/NAS/SJ/actquant/search_tf5 = branch search-tf5, /NAS/SJ/actquant/rloop = branch rloop-records); nothing is copied to
# /SSD/actquant_rloop any more. Bring code / records to gs15 with git (commit + push on one side, pull on the other);
# inputs that are not in git go to /NAS/SJ/actquant/<path> or /SSD (models: /NAS/SJ/actquant/models) by hand.
echo "push.sh is retired (E-0052 rev 1): sync code and records through git branches search-tf5 / rloop-records; see tools/gs15/MOVE.md" >&2
exit 2
