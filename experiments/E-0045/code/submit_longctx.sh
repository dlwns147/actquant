#!/bin/bash
# E-0045 rev 1-2 (D-028 / D-029) GPU validation of the Blackwell attention policy: code/longctx_validate.py.
#   bash code/submit_longctx.sh slurm-smoke  the same pair for Llama at 16K only (results/smoke/longctx_L40S_*)
#   bash code/submit_longctx.sh slurm   L40S reference pair (same GPU type, same prompts), lengths 16K / 32K / 64K:
#        E-0045-lc-L40S-tf4fa2-<m>  old image actquant:260518 (torch 2.5.1, tf 4.51.3) + flash_attention_2 (the FA2 path)
#        E-0045-lc-L40S-tf5sdpa-<m> new Slurm image (tf5_job.sh, after build-r2 1750588) + sdpa under the policy
#   bash code/submit_longctx.sh gs15-smoke   one run first: Llama, 16K, every mode / style (results/smoke/longctx_gs15_llama)
#   bash code/submit_longctx.sh gs15    RTXPro6000 (sm_120) on gs15, image actquant:tf5-gs15 (E-0046), 16K..128K:
#        E-0045-lc-gs15-tf5-<m>    copies the two models to gs15:/SSD/actquant_rloop/models (once, no original/),
#                                  pushes code/ + search_tf5 (tools/gs15/push.sh), one free GPU per model (run.sh)
# m in {llama (Llama-3.1-8B-Instruct), qwen3 (Qwen3-8B, YaRN 4.0 over 32,768 -> 131,072)}.
set -eu
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; EC=/NAS/SJ/actquant/rloop/experiments/E-0045
J=${E}/jobs.jsonl; LG=${E}/results/logs; mkdir -p ${LG} ${E}/results/longctx
REV=$(cd ${E} && find code -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
WHEELS="pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl"
OLDJ=/login2-data/leesangjun/sbatch/actquant/cpu_job.sh; NEWJ=/login2-data/leesangjun/sbatch/actquant/tf5_job.sh
PY="python3 -u ${EC}/code/longctx_validate.py"
INP=${EC}/results/longctx/inputs
now() { date +%Y-%m-%dT%H:%M:%S; }
js() { python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; }
stamp_wrap() {
	echo "s=\$(date +%s); echo START \$s \$(hostname) GPUS=\$CUDA_VISIBLE_DEVICES; $2; rc=\$?; e=\$(date +%s); echo EXIT \$rc \$e; echo \"{\\\"run_id\\\": \\\"$1\\\", \\\"event\\\": \\\"end\\\", \\\"status\\\": \\\"\$([ \$rc = 0 ] && echo done || echo failed)\\\", \\\"rc\\\": \$rc, \\\"start\\\": \$s, \\\"end\\\": \$e}\" >> ${J}; exit \$rc"
}
slurm_launch() {  # $1 run_id, $2 sbatch args, $3 command
	local body; body=$(stamp_wrap "$1" "$3")
	printf '{"run_id": "%s", "exp": "E-0045", "event": "launch", "launched": "%s", "where": "slurm", "gpus": 1, "gpu_ids": "", "gpu_type": "L40S", "log": "experiments/E-0045/results/logs/%s.log", "cmd": %s, "code_rev": "%s", "status": "running"}\n' \
		"$1" "$(now)" "$1" "$(js "$3")" "$REV" >> ${J}
	local jid; jid=$(sbatch --parsable $2 -J aqrl_$1 -o ${LG}/$1.log --wrap "bash -c '${body}'")
	printf '{"run_id": "%s", "event": "submitted", "job_id": "%s"}\n' "$1" "$jid" >> ${J}
	echo "$1 $jid"
}
case "${1:-}" in
slurm|slurm-smoke)
	BUILD=${BUILD_JOB:-1750588}
	G="-p L40S -q normal --gres=gpu:1 --cpus-per-task=4 --mem=64G"
	if [ $1 = slurm-smoke ]; then MODELS=llama; LENS=16384; SFX=smoke-; D=${EC}/results/smoke/longctx_
	else MODELS="llama qwen3"; LENS=16384,32768,65536; SFX=; D=${EC}/results/longctx/; fi
	for m in ${MODELS}; do
		slurm_launch E-0045-lc-${SFX}L40S-tf4fa2-$m "$G" \
			"bash ${OLDJ} \"${WHEELS} && cd /NAS/SJ/actquant/search_tf5 && ${PY} --model $m --attn flash_attention_2 --lengths ${LENS} --out ${D}L40S_tf4fa2_$m --inputs ${INP}\""
		dep=""; [ -n "$(squeue -h -j ${BUILD} 2>/dev/null)" ] && dep="--dependency=afterok:${BUILD}"
		slurm_launch E-0045-lc-${SFX}L40S-tf5sdpa-$m "$G $dep" \
			"bash ${NEWJ} \"cd /NAS/SJ/actquant/search_tf5 && ${PY} --model $m --attn sdpa --lengths ${LENS} --out ${D}L40S_tf5sdpa_$m --inputs ${INP}\""
	done
	;;
gs15|gs15-smoke)
	T=/login2-data/leesangjun/SJ/actquant/rloop/tools/gs15; source ${T}/common.sh
	gs15 "docker image inspect ${GS15_IMAGE_tf5} > /dev/null 2>&1" || { echo "missing ${GS15_IMAGE_tf5} on gs15 (E-0046 builds it)"; exit 3; }
	for mp in Qwen/Qwen3-8B meta-llama/Llama-3.1-8B-Instruct; do
		gs15 "mkdir -p ${GS15_ROOT}/models/${mp}"
		rsync -a --exclude=/original/ -e "${GS15_RSYNC_SSH}" /data-store1/leesangjun/SSD/huggingface/${mp}/ ${GS15_HOST}:${GS15_ROOT}/models/${mp}/
		echo "model ${mp} on gs15"
	done
	bash ${T}/push.sh E-0045
	FREE=$(bash ${T}/free_gpus.sh); echo "free gs15 GPUs: ${FREE}"
	MODE=$1; set -- $(echo "${FREE}" | tr ',' ' ')
	if [ ${MODE} = gs15-smoke ]; then MODELS="llama"; else MODELS="llama qwen3"; fi
	[ $# -ge $(echo ${MODELS} | wc -w) ] || { echo "not enough free GPUs: '${FREE}'"; exit 4; }
	gi=1
	for m in ${MODELS}; do
		g=${!gi}; gi=$((gi + 1))
		if [ ${MODE} = gs15-smoke ]; then  # one model, one length, every mode / style (rule 7 smoke)
			rid=E-0045-lc-gs15-smoke-$m; lens=16384; o=${EC}/results/smoke/longctx_gs15_$m
		else
			rid=E-0045-lc-gs15-tf5-$m; lens=16384,32768,65536,131072; o=${EC}/results/longctx/gs15_tf5_$m
		fi
		cmd="LC_HF=${GS15_ROOT}/models ${PY} --model $m --attn sdpa --lengths ${lens} --out ${o} --inputs ${INP}"
		out=$(bash ${T}/run.sh E-0045 ${rid} ${g} tf5 "${cmd}") || { echo "${out}"; exit 5; }
		echo "${out}"
		echo "${out}" | tail -1 | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); d["code_rev"]=sys.argv[1]; print(json.dumps(d))' "${REV}" >> ${J}
		printf '{"run_id": "%s", "event": "submitted", "container": "aqrl_E-0045_%s", "where": "ssh:gs15:gpu%s"}\n' "${rid}" "${rid}" "${g}" >> ${J}
	done
	;;
*) sed -n '2,10p' "$0"; exit 2;;
esac
