#!/bin/bash
# prep_gs15.sh — run code/prep_inputs.py on gs15 in a CPU-only container (no GPU; Slurm CPU partitions drained 12-09)
# aqrl_E-0051_E-0051-prep-gs15 (image tf5, user eco_user, HF hub online only for the public launch/gov_report dataset).
# Log: results/logs/E-0051-prep-gs15.log (START / EXIT stamps), rc in runs/E-0051-prep-gs15.rc.
source /login2-data/leesangjun/SJ/actquant/rloop/tools/gs15/common.sh
E=E-0051; RID=E-0051-prep-gs15; D=$GS15_ROOT/$E; NAME=aqrl_${E}_${RID}
LOGC=/NAS/SJ/actquant/rloop/experiments/$E/results/logs/$RID.log
gs15 bash -s <<EOS
set -u
mkdir -p $D/runs $D/home/hf $D/nas/actquant/rloop/experiments/$E/results/logs
cat > $D/runs/$RID.sh <<'RUNEOF'
#!/bin/bash
cd /NAS/SJ/actquant/search_tf5 || exit 98
s=\$(date +%s); echo "START \$s gs15 GPUS=none container=$NAME stack=tf5"
python3 -u /NAS/SJ/actquant/rloop/experiments/$E/code/prep_inputs.py /NAS/SJ/actquant/rloop/experiments/$E/results/inputs
rc=\$?; e=\$(date +%s); echo "EXIT \$rc \$e"
echo "\$rc \$s \$e" > $D/runs/$RID.rc
exit \$rc
RUNEOF
docker run -d --name $NAME --cpus 4 --user $GS15_UIDGID \
  -e HOME=$D/home -e USER=eco_user -e HF_HOME=$D/home/hf -e HF_HUB_OFFLINE=0 -e HF_DATASETS_OFFLINE=0 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
  -v $D:$D -v $D/nas:/NAS/SJ -v $D/nas:/login2-data/leesangjun/SJ -v /SSD/huggingface:/SSD/huggingface:ro -v $D/ssd/hf_home:/SSD/hf_home:ro \
  $GS15_IMAGE_tf5 bash -c "bash $D/runs/$RID.sh > $LOGC 2>&1" && echo started
EOS
