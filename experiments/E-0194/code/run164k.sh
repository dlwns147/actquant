#!/bin/bash
# run164k.sh PART...: run164h.sh with one text a batch and all three switch times at once (3 rows, half of the 53 GB of six): a 46 GB card
B=1 bash "$(dirname "$0")/run164h.sh" "$@"
