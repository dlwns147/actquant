#!/bin/bash
# E-0118 p1 (2) codec oracle (= E-0109 oracle109.sh recipe) on the S-20 / S-30 KERNEL plans (32 -> 16): vLLM part test98v.py (2 short200 items,
# cap 1024, arm K3S5, E67 -> the kernel plan) then the tf5 part oracle109.py (E-0118 copy) vs statecodecs.fit_codes with that plan. Inside job118 (env118o.sh).
X=/SSD/actquant_rloop/E-0118
for S in ${@:-S20 S30}; do                                    # p3: plan names as args (oracle118.sh ALL16)
  mkdir -p $X/oracle_$S/e67/results; python -c "import sys; sys.path.insert(0,'$X/code'); import s32_118; s32_118.kernel_plan('$X/plans/plan_$S.pt', '$X/oracle_$S/e67/results/gga_plan.pt')"
  export E67=$X/oracle_$S/e67; export E109_PLAN=$X/oracle_$S/e67/results/gga_plan.pt
  python /SSD/actquant_rloop/work/e98v_code/code/test98v.py --arm K3S5 --out $X/oracle_$S > $X/logs/oracle_test_$S.log 2>&1; echo "rc $? test $S"
  ( source /SSD/actquant_rloop/work/rloop/experiments/E-0098/code/env.sh; export PYTHONPATH=$X/code:/SSD/actquant_rloop/work/rloop/experiments/E-0067/code:$PYTHONPATH; cd $TF5
    python $X/code/oracle109.py $X/oracle_$S/dump_K3S5.pt > $X/oracle_$S/oracle118.json 2> $X/logs/oracle_$S.err; echo "rc $? oracle $S" )
done
