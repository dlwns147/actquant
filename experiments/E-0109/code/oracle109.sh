#!/bin/bash
# vLLM-venv part (test98v dumps, 2 short200 items, arm K3S5 with the plan override) then tf5 part (oracle109.py vs statecodecs.fit_codes with that plan). Inside job109.sh env.
X=/SSD/actquant_rloop/E-0109
for B in 5 6; do
  export E67=$X/e67_b$B; export E109_PLAN=$X/gga_plan_b$B.pt; mkdir -p $X/oracle_b$B
  python /SSD/actquant_rloop/work/e98v_code/code/test98v.py --arm K3S5 --out $X/oracle_b$B > $X/logs/oracle_test_b$B.log 2>&1; echo "rc $? test b$B"
  ( source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; export PYTHONPATH=$X/code:/SSD/actquant_rloop/work/rloop/experiments/E-0067/code:$PYTHONPATH; cd $TF5
    python $X/code/oracle109.py $X/oracle_b$B/dump_K3S5.pt > $X/oracle_b$B/oracle109.json 2> $X/logs/oracle_b$B.err; echo "rc $? oracle b$B" )
done
