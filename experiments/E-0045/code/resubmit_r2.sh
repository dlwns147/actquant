#!/bin/bash
# E-0045 resubmission (call exec_4, 2026-12-08): the 12 jobs of submit_phase1.sh + submit_phase2.sh smoke were purged
# unstarted during the 12-07/08 cluster maintenance. Same commands, partitions and dependencies; run_id = old id + "-r2",
# launch line carries "supersedes": <old run_id>.
set -eu
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; EC=/NAS/SJ/actquant/rloop/experiments/E-0045
J=${E}/jobs.jsonl; L=${E}/results/logs; mkdir -p ${L} ${E}/results/check
REV=$(cd ${E} && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
WHEELS="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
OLDJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh; NEWJ=/login2-data/leesangjun/sbatch/actquant/tf5_job.sh
now() { date +%Y-%m-%dT%H:%M:%S; }
stamp_wrap() {
	echo "s=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; $2; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$1\\\", \\\"event\\\": \\\"end\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> ${J}; exit \$rc"
}
launch() {  # $1 old run_id, $2 gpu_type label, $3 gpus, $4 sbatch args, $5 command
	local old=$1 rid=$1-r2 body; body=$(stamp_wrap "$rid" "$5")
	printf '{"run_id": "%s", "exp": "E-0045", "event": "launch", "launched": "%s", "where": "slurm", "gpus": %s, "gpu_ids": "", "gpu_type": "%s", "log": "experiments/E-0045/results/logs/%s.log", "cmd": %s, "code_rev": "%s", "status": "running", "supersedes": "%s"}\n' \
		"$rid" "$(now)" "$3" "$2" "$rid" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$5")" "$REV" "$old" >> ${J}
	local jid; jid=$(sbatch --parsable $4 -J aqrl_${rid} -o ${L}/${rid}.log --wrap "bash -c '${body}'")
	printf '{"run_id": "%s", "event": "submitted", "job_id": "%s"}\n' "$rid" "$jid" >> ${J}
	echo "$rid $jid"; LAST=$jid
}
G="--gres=gpu:1 --cpus-per-task=4 --mem=64G"
# phase 1: build -> six GPU checks
launch E-0045-build "L40S|RTX6000ADA|A6000" 1 "-p L40S,RTX6000ADA,A6000 -q normal $G" "bash ${E}/code/build_tf5.sh"
B=$LAST
for t in RTXPro6000:normal L40S:normal RTX6000ADA:normal A6000:normal A100-80GB:add_hpgpu H200:add_hpgpu; do
	p=${t%%:*}; q=${t#*:}
	launch E-0045-check-${p} "$p" 1 "-p $p -q $q $G --dependency=afterok:${B}" \
		"bash ${NEWJ} \"cd /NAS/SJ/actquant/search_tf5 && python3 -u ${EC}/code/check_gpu.py ${EC}/results/check/${p}.json\""
done
# phase 2 smoke: prep -> smokes (new image also after build)
gpu_args() { echo "-p $1 -q normal --gres=gpu:1 --cpus-per-task=4 --mem=96G"; }
probe() {
	local c="cd /NAS/SJ/actquant/search_tf5 && KV_STRIDE_KEEP=1 python3 -u ${EC}/code/regress_b.py --model $2 --inputs ${EC}/results/b_inputs --out $3 $4"
	if [ "$1" = old ]; then echo "bash ${OLDJ} \"${WHEELS} && ${c}\""; else echo "bash ${NEWJ} \"${c}\""; fi
}
launch E-0045-prep cpu 0 "-p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G" \
	"bash ${OLDJ} \"${WHEELS} && python3 -u ${EC}/code/prep_b.py ${EC}/results/b_inputs\""
P=$LAST
for st in old new; do
	dep="--dependency=afterok:${P}"; [ $st = new ] && dep="--dependency=afterok:${P}:${B}"
	launch E-0045-smoke-${st}-L40S-qwen3 L40S 1 "$(gpu_args L40S) ${dep}" "$(probe $st qwen3 ${EC}/results/smoke/${st}_L40S_qwen3 '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs knap7')"
	launch E-0045-smoke-${st}-L40S-llama L40S 1 "$(gpu_args L40S) ${dep}" "$(probe $st llama ${EC}/results/smoke/${st}_L40S_llama '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs kivi2_think64')"
done
