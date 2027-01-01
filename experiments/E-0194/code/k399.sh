#!/bin/bash
# k399.sh SPEC.. = k371c.sh with 60 slots (step 399, arms Ot, Oz: KV stays at 4 bit, the store of 100 rows needs 16.9 GiB where Og needs 9.1; r5176 died of it at the 25th prompt). Rows run to their own seeds, so the slot count changes the batch only
export RF_SLOTS=60; exec bash "$(dirname "$0")/k371c.sh" "$@"
