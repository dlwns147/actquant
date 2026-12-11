#!/bin/bash
# gs14.sh — E-0048 L40S items on gs14 (D-033: kernel tests on gs14 when a GPU is free), replacing the drained Slurm L40S jobs.
#   gs14.sh push                 code/ + search_tf5 tree -> gs14:/SSD/actquant_rloop/E-0048/nas (same layout as gs15)
#   gs14.sh env                  detached container aqrl_E-0048_gs14-env (no GPU): venv /SSD/actquant_rloop/E-0048/venv
#                                (torch 2.11.0+cu126 -- driver 560 = CUDA 12.6 -- + transformers 5.26.0 as on gs15's tf5 image,
#                                kivi_gemv built for sm_89 from search_tf5/quant/kivi_utils), from image
#                                pytorch/all_set:2.6.0-cuda12.6-cudnn9-devel (already on gs14; nvcc 12.6)
#   gs14.sh run <run_id> <gpu> "<cmd>"   detached container aqrl_E-0048_<run_id> on one free GPU, cmd run with the venv's
#                                python from /NAS/SJ/actquant/search_tf5; log results/logs/<run_id>.log (START / EXIT stamps)
#   gs14.sh pull                 results/ back (logs, unit_L40S, bench_L40S)
#   gs14.sh clean                remove our exited containers and /SSD/actquant_rloop/E-0048
set -u -o pipefail
H=gs02-gs14
SSH="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ConnectTimeout=20 -o BatchMode=yes"
RS="ssh -F /login2-data/leesangjun/.ssh/origin.conf -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=20 -o BatchMode=yes"
E=E-0048; D=/SSD/actquant_rloop/$E; IMG=pytorch/all_set:2.6.0-cuda12.6-cudnn9-devel; U=1002:1002
SRC=/login2-data/leesangjun/SJ/actquant/rloop/experiments/$E
case "$1" in
push)
  $SSH $H "mkdir -p $D/nas/actquant/rloop/experiments/$E/results/logs $D/home $D/runs" || exit 1
  rsync -a -e "$RS" --delete --exclude=__pycache__ "$SRC/code/" "$H:$D/nas/actquant/rloop/experiments/$E/code/" || exit 1
  rsync -a -e "$RS" --delete --exclude=/save/ --exclude=/data_local/ --exclude=/out/ --exclude=/paper/ --exclude=/prev/ \
    --exclude=__pycache__ --exclude=/.git/ --exclude=/quant/kivi_utils/build/ --exclude='/quant/kivi_utils/*.so' \
    --exclude='/quant/kivi_utils/*.egg-info' --exclude='/*.log' \
    /login2-data/leesangjun/SJ/actquant/search_tf5/ "$H:$D/nas/actquant/search_tf5/" || exit 1
  echo pushed ;;
env)
  $SSH $H bash -s <<EOF
set -u
cat > $D/runs/env.sh <<'X'
s=\$(date +%s); echo "START \$s gs14 env"
set -e
python -m venv $D/venv
. $D/venv/bin/activate
export PIP_NO_CACHE_DIR=1
pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu126
pip install -q "transformers==5.26.0" accelerate datasets hqq "pymoo==0.6.1.3" tqdm scipy scikit-learn pandas pyarrow matplotlib ninja setuptools wheel
python -c "import torch; assert torch.__version__.startswith('2.11.0'), torch.__version__"
rm -rf $D/kivi_src; mkdir -p $D/kivi_src; cp -r $D/nas/actquant/search_tf5/quant/kivi_utils/setup.py $D/nas/actquant/search_tf5/quant/kivi_utils/csrc $D/kivi_src/
cd $D/kivi_src && TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=8 pip install -q --no-build-isolation . && cd / && rm -rf $D/kivi_src
python -c "import torch, transformers, kivi_gemv; print('STACK', torch.__version__, torch.version.cuda, transformers.__version__, kivi_gemv.__file__)"
set +e
e=\$(date +%s); echo "EXIT 0 \$e"
X
docker run -d --name aqrl_${E}_gs14-env --user $U -e HOME=$D/home -v $D:$D --entrypoint bash $IMG \
  -c "bash $D/runs/env.sh > $D/nas/actquant/rloop/experiments/$E/results/logs/E-0048-gs14-env.log 2>&1" > /dev/null && echo started
EOF
  ;;
run)
  RID=$2; G=$3; CMD=$4
  $SSH $H bash -s <<EOF
set -u
u=\$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)
bus=\$(nvidia-smi -i $G --query-gpu=pci.bus_id --format=csv,noheader)
nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | grep -qi "\${bus#0000}" && { echo "gpu $G busy (process)"; exit 4; }
[ "\$u" -lt 1024 ] || { echo "gpu $G busy (\$u MiB)"; exit 4; }
cat > $D/runs/$RID.sh <<'X'
cd /NAS/SJ/actquant/search_tf5 || exit 98
s=\$(date +%s); echo "START \$s gs14 GPUS=$G"
. $D/venv/bin/activate
$CMD
rc=\$?; e=\$(date +%s); echo "EXIT \$rc \$e"
echo "\$rc \$s \$e" > $D/runs/$RID.rc
exit \$rc
X
docker run -d --name aqrl_${E}_$RID --gpus '"device=$G"' --cpus 4 --ipc=host --user $U \
  -e HOME=$D/home -e USER=eco_user -e LOGNAME=eco_user -e HF_HOME=$D/home/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TRITON_CACHE_DIR=$D/home/triton \
  -e PYTHONUNBUFFERED=1 -v $D:$D -v $D/nas:/NAS/SJ -v $D/nas:/login2-data/leesangjun/SJ -v /SSD/huggingface:/SSD/huggingface:ro \
  --entrypoint bash $IMG -c "bash $D/runs/$RID.sh > $D/nas/actquant/rloop/experiments/$E/results/logs/$RID.log 2>&1" > /dev/null && echo started
EOF
  ;;
pull)
  rsync -a -e "$RS" "$H:$D/nas/actquant/rloop/experiments/$E/results/" "$SRC/results/" ;;
clean)
  $SSH $H "for c in \$(docker ps -a --filter name=aqrl_${E}_ --filter status=exited --format '{{.Names}}'); do docker rm \$c; done; \
    docker run --rm --user $U -v /SSD/actquant_rloop:/SSD/actquant_rloop --entrypoint bash $IMG -c 'rm -rf $D'; ls /SSD/actquant_rloop" ;;
esac
