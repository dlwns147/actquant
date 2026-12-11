#!/bin/bash
# E-0045 phase 1: submit the image build (48 GB pool; RTXPro6000 is in ADMIN maintenance on 12-07) and the six per-GPU-type checks (afterok).
set -eu
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; J=${E}/jobs.jsonl; L=${E}/results/logs; mkdir -p ${L} ${E}/results/check
REV=$(cd ${E} && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
now() { date +%Y-%m-%dT%H:%M:%S; }
stamp_wrap() {  # $1 run_id, $2 command -> the bash -c body with START / EXIT stamps and the end line
	echo "s=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; $2; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$1\\\", \\\"event\\\": \\\"end\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> ${J}; exit \$rc"
}
launch() {  # $1 run_id, $2 gpu_type label, $3 sbatch partition/qos args, $4 command, $5 extra sbatch args
	local rid=$1 body; body=$(stamp_wrap "$1" "$4")
	printf '{"run_id": "%s", "exp": "E-0045", "event": "launch", "launched": "%s", "where": "slurm", "gpus": 1, "gpu_ids": "", "gpu_type": "%s", "log": "experiments/E-0045/results/logs/%s.log", "cmd": %s, "code_rev": "%s", "status": "running"}\n' \
		"$rid" "$(now)" "$2" "$rid" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$4")" "$REV" >> ${J}
	local jid; jid=$(sbatch --parsable $3 $5 --gres=gpu:1 --cpus-per-task=4 --mem=64G -J aqrl_${rid} -o ${L}/${rid}.log --wrap "bash -c '${body}'")
	printf '{"run_id": "%s", "event": "submitted", "job_id": "%s"}\n' "$rid" "$jid" >> ${J}
	echo "$rid $jid"; LAST=$jid
}
launch E-0045-build "L40S|RTX6000ADA|A6000" "-p L40S,RTX6000ADA,A6000 -q normal" "bash ${E}/code/build_tf5.sh" ""
B=$LAST
for t in RTXPro6000:normal L40S:normal RTX6000ADA:normal A6000:normal A100-80GB:add_hpgpu H200:add_hpgpu; do
	p=${t%%:*}; q=${t#*:}
	launch E-0045-check-${p} "$p" "-p $p -q $q" \
		"bash /login2-data/leesangjun/sbatch/actquant/tf5_job.sh \"cd /NAS/SJ/actquant/search_tf5 && python3 -u /NAS/SJ/actquant/rloop/experiments/E-0045/code/check_gpu.py /NAS/SJ/actquant/rloop/experiments/E-0045/results/check/${p}.json\"" \
		"--dependency=afterok:${B}"
done
