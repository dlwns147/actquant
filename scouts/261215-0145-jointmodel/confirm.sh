#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
CL_MODEL=sonnet cl "$PWD/$B/confirm_accept" "$PWD/$B/confirm_accept.md" "$PWD/$B/confirm_accept.json"; touch $B/confirm.done
