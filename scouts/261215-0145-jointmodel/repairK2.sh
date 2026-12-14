#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxm "$PWD/$B/repair_K2_fresh" "$PWD/$B/repair_1_K2.md" "$PWD/$B/repair_1_K2.jsonl"; touch $B/repairK2.done
