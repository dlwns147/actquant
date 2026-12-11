#!/bin/bash
# E-0045 phase 2 submissions.  bash code/submit_phase2.sh smoke|full [build_job_id] [prep_job_id]
#  smoke: E-0045-prep (CPU, old image: identical inputs) + one-window smokes (1 wiki, 1 gov, 1 json_kv; qwen3 knap7, llama
#         kivi2_think64) on old and new image, L40S only (afterok prep; new image also afterok build).
#  full : old L40S vs new L40S vs new RTXPro6000, per model: one FP16 job (--cfgs none) + one job per configuration (--skip_fp).
# Arms of one comparison run in different jobs -> pinned to one GPU type per arm (-p L40S / -p RTXPro6000), recorded in jobs.jsonl.
set -eu
MODE=$1; BUILD=${2:-}; PREP=${3:-}
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; EC=/NAS/SJ/actquant/rloop/experiments/E-0045
J=${E}/jobs.jsonl; L=${E}/results/logs; mkdir -p ${L}
REV=$(cd ${E} && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
WHEELS="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
OLDJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh; NEWJ=/login2-data/leesangjun/sbatch/actquant/tf5_job.sh
now() { date +%Y-%m-%dT%H:%M:%S; }
stamp_wrap() {
	echo "s=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; $2; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$1\\\", \\\"event\\\": \\\"end\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> ${J}; exit \$rc"
}
launch() {  # $1 run_id, $2 gpu_type label, $3 gpus, $4 sbatch args, $5 command
	local rid=$1 body; body=$(stamp_wrap "$1" "$5")
	printf '{"run_id": "%s", "exp": "E-0045", "event": "launch", "launched": "%s", "where": "slurm", "gpus": %s, "gpu_ids": "", "gpu_type": "%s", "log": "experiments/E-0045/results/logs/%s.log", "cmd": %s, "code_rev": "%s", "status": "running"}\n' \
		"$rid" "$(now)" "$3" "$2" "$rid" "$(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$5")" "$REV" >> ${J}
	local jid; jid=$(sbatch --parsable $4 -J aqrl_${rid} -o ${L}/${rid}.log --wrap "bash -c '${body}'")
	printf '{"run_id": "%s", "event": "submitted", "job_id": "%s"}\n' "$rid" "$jid" >> ${J}
	echo "$rid $jid"; LAST=$jid
}
gpu_args() { echo "-p $1 -q normal --gres=gpu:1 --cpus-per-task=4 --mem=96G"; }
probe() {  # $1 stack old|new, $2 model, $3 out dir (container path), $4 extra args
	local c="cd /NAS/SJ/actquant/search_tf5 && KV_STRIDE_KEEP=1 python3 -u ${EC}/code/regress_b.py --model $2 --inputs ${EC}/results/b_inputs --out $3 $4"
	if [ "$1" = old ]; then echo "bash ${OLDJ} \"${WHEELS} && ${c}\""; else echo "bash ${NEWJ} \"${c}\""; fi
}
if [ "$MODE" = smoke ]; then
	[ -n "$BUILD" ] || { echo "need build job id"; exit 2; }
	launch E-0045-prep cpu 0 "-p cpu-max16,cpu-max10,cpu-max24 -q nogpu -c 4 --mem=32G" \
		"bash ${OLDJ} \"${WHEELS} && python3 -u ${EC}/code/prep_b.py ${EC}/results/b_inputs\""
	P=$LAST
	for st in old new; do
		dep="--dependency=afterok:${P}"; [ $st = new ] && dep="--dependency=afterok:${P}:${BUILD}"
		launch E-0045-smoke-${st}-L40S-qwen3 L40S 1 "$(gpu_args L40S) ${dep}" "$(probe $st qwen3 ${EC}/results/smoke/${st}_L40S_qwen3 '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs knap7')"
		launch E-0045-smoke-${st}-L40S-llama L40S 1 "$(gpu_args L40S) ${dep}" "$(probe $st llama ${EC}/results/smoke/${st}_L40S_llama '--n_wiki 1 --n_gov 1 --n_json 1 --cfgs kivi2_think64')"
	done
elif [ "$MODE" = full ]; then
	for sg in old:L40S new:L40S new:RTXPro6000; do
		st=${sg%%:*}; g=${sg#*:}
		for u in qwen3:F qwen3:s0le6 qwen3:knap7 qwen3:band_5.155_01 qwen3:band_5.762_00 llama:F llama:kivi2_think64; do
			m=${u%%:*}; c=${u#*:}
			if [ "$c" = F ]; then x='--cfgs none'; else x="--cfgs ${c} --skip_fp"; fi
			launch E-0045-${st}-${g}-${m}-${c} ${g} 1 "$(gpu_args ${g})" "$(probe $st $m ${EC}/results/regress/${st}_${g}_${m}_${c} "$x")"
		done
	done
else
	echo "mode smoke|full"; exit 2
fi
