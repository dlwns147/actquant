#!/bin/bash
# fresh194.sh: 546 new ZebraLogic puzzles (seed 194003, grid mix of the benchmark's 546, generator and MULT of E-0187)
set -eu; export PYTHONPATH=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/zebra_fresh/pylib E169_MULT='{"not_in":2.6,"same":0.85,"left_direct":0.8,"right_some":1.35,"between2":0.7,"between1":0.9}'
python3.11 /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/gen_zebra194.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/zebra_fresh194/templates.json /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/zebra_fresh194/mix546.json /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/zebra_fresh194/gen.json 194003 | tail -3
python3.11 /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0194/code/build_zebra_items194.py /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/zebra_fresh194 | tail -8
