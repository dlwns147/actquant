#!/bin/bash
# E-0044 rev 6: the full run is started by code/drive.sh on gs15 (Slurm launcher of revisions 1-5 retired, D-040).
#   from the project root:  source scripts/kit.sh; bg E-0044 drive <hours> bash experiments/E-0044/code/drive.sh [smoke|full]
# 'smoke' (default) runs the smoke, the gate (code/gate.py) and then the full run; 'full' skips to the full run.
echo "see the header: run code/drive.sh through the kit's bg helper" >&2; exit 2
