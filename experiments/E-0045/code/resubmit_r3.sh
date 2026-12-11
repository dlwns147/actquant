#!/bin/bash
# E-0045 exec_6 (2026-12-08): build-r2 1750588 was redundant (E-0046 tar /data-store1/leesangjun/images/actquant_tf5_261208.tar,
# tag actquant:tf5-gs15; tf5_job.sh now loads it) -> it and its dependents were cancelled. Same commands as resubmit_r2.sh,
# without the build dependency: six checks (-r3), new-image smokes (-r3, afterok prep-r2 only), L40S tf5 long-context smoke (-r2).
set -eu
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; EC=/NAS/SJ/actquant/rloop/experiments/E-0045
J=${E}/jobs.jsonl; L=${E}/results/logs; mkdir -p ${L} ${E}/results/check
REV=$(cd ${E} && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
NEWJ=/login2-data/leesangjun/sbatch/actquant/tf5_job.sh; PREP=${PREP_JOB:-1750595}
now() { date +%Y-%m-%dT%H:%M:%S; }
stamp_wrap() {
	echo "s=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; $2; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$1\\\", \\\"event\\\": \\\"end\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> ${J}; exit \$rc"
}
launch() {  # $1 run_id, $2 supersedes, $3 gpu_type, $4 sbatch args, $5 command
	local rid=$1 body; body=$(stamp_wrap "$rid" "$5")
	printf '{"run_id": "%s", "exp": "E-0045", "event": "launch", "launched": "%s", "where": "slurm", "gpus": 1, "gpu_ids": "", "gpu_type": "%s", "image": "actquant:tf5-gs15 (actquant_tf5_261208.tar)", "log": "experiments/E-0045/results/logs/%s.log", "cmd": %s, "code_rev": "%s", "status": "running", "supersedes": "%s"}\n' \
		"$rid" "$(now)" "$3" "$rid" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$5")" "$REV" "$2" >> ${J}
	local jid; jid=$(sbatch --parsable $4 -J aqrl_${rid} -o ${L}/${rid}.log --wrap "bash -c '${body}'")
	printf '{"run_id": "%s", "event": "submitted", "job_id": "%s"}\n' "$rid" "$jid" >> ${J}
	echo "$rid $jid"
}
G="--gres=gpu:1 --cpus-per-task=4 --mem=64G"
for t in RTXPro6000:normal L40S:normal RTX6000ADA:normal A6000:normal A100-80GB:add_hpgpu H200:add_hpgpu; do
	p=${t%%:*}; q=${t#*:}
	launch E-0045-check-${p}-r3 E-0045-check-${p}-r2 "$p" "-p $p -q $q $G" \
		"bash ${NEWJ} \"cd /NAS/SJ/actquant/search_tf5 && python3 -u ${EC}/code/check_gpu.py ${EC}/results/check/${p}.json\""
done
dep=""; [ -n "$(squeue -h -j ${PREP} 2>/dev/null)" ] && dep="--dependency=afterok:${PREP}"
S="-p L40S -q normal --gres=gpu:1 --cpus-per-task=4 --mem=96G"
c() { echo "bash ${NEWJ} \"cd /NAS/SJ/actquant/search_tf5 && KV_STRIDE_KEEP=1 python3 -u ${EC}/code/regress_b.py --model $1 --inputs ${EC}/results/b_inputs --out ${EC}/results/smoke/new_L40S_$1 $2\""; }
launch E-0045-smoke-new-L40S-qwen3-r3 E-0045-smoke-new-L40S-qwen3-r2 L40S "$S $dep" "$(c qwen3 '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs knap7')"
launch E-0045-smoke-new-L40S-llama-r3 E-0045-smoke-new-L40S-llama-r2 L40S "$S $dep" "$(c llama '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs kivi2_think64')"
launch E-0045-lc-smoke-L40S-tf5sdpa-llama-r2 E-0045-lc-smoke-L40S-tf5sdpa-llama L40S "-p L40S -q normal $G" \
	"bash ${NEWJ} \"cd /NAS/SJ/actquant/search_tf5 && python3 -u ${EC}/code/longctx_validate.py --model llama --attn sdpa --lengths 16384 --out ${EC}/results/smoke/longctx_L40S_tf5sdpa_llama --inputs ${EC}/results/longctx/inputs\""
