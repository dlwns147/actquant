#!/bin/bash
# Runs INSIDE the container (cwd search_tf5, env.sh sourced). smoke_cluster.sh <tag>: gs15 smokes repeated -> results/smoke/slurm_<tag>/ : (1) A0 arm_chain smoke (2 items, cap 256, B 2), (2) stage 3s S smoke (floor,s2, 2 traces, 16 rows).
O=$E98/results/smoke/slurm_$1; mkdir -p $O
python -c 'import torch,transformers; print("torch",torch.__version__,"tf",transformers.__version__,torch.cuda.get_device_name(0))'
python -u $E98/code/run97m.py --arm w4fp --name A0_w4fp --out $O --sel smoke --nitems 2 --cap 256 --B 2 || exit $?
python -u $E98/code/freeze98.py --rows floor,s2 --limit 2 --batch-rows 16 --merge $E98/results/freeze,$E98/results/freeze_a6_smoke --allow-missing --out $O/s16
