#!/bin/bash
# E-0121 launcher (Slurm, tools/slurm/vllm_job.sbatch): push | sub <rid> <pool> <time> "<cmd>"   (pool: h200 = -p H200 -q add_hpgpu, zt = -p H200-ZT -q zt, pcie = -p H200-PCIe-ZT -q zt)
# Writes the submitted line to experiments/E-0121/jobs.jsonl; the sbatch adds started / end lines.
P=/login2-data/leesangjun/SJ/actquant/rloop; X=$P/experiments/E-0121; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121
case $1 in
  push) mkdir -p $A/code $A/items $A/plans; rsync -a --exclude __pycache__ $X/code/ $A/code/; rsync -a $X/items/ $A/items/; rsync -a $X/results/plans/ $A/plans/;;
  sub) RID=$2; case $3 in h200) PQ="-p H200 -q add_hpgpu";; zt) PQ="-p H200-ZT -q zt";; pcie) PQ="-p H200-PCIe-ZT -q zt";; ada) PQ="-p RTX6000ADA -q normal";; *) echo bad pool; exit 2;; esac
       C64=$(printf '%s' "$5" | base64 -w0)
       out=$(cd $P && sbatch -J aqrl_E0121_$RID $PQ -t $4 --export=ALL,E=E-0121,RID=$RID,ENVF=${ENVF:-env121v.sh},CMD64=$C64 tools/slurm/vllm_job.sbatch) || exit 1
       jid=$(echo $out | awk '{print $NF}'); echo "$out"
       python3 -c 'import json,sys; a=sys.argv; print(json.dumps(dict(run_id=a[1],exp="E-0121",event="submitted",launched=a[2],where="slurm:"+a[3],pool=a[4],cmd=a[5])))' "$RID" "$(date -Is)" "$jid" "$PQ" "$5" >> $X/jobs.jsonl;;
esac
