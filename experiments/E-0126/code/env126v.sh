# E-0126 p3 vLLM env (Slurm tools/slurm/vllm_job.sbatch, cwd /SSD/actquant_rloop/E-0126): = E-0125 env125.sh with the E-0125 code copied to p3/vcode
# (fq125, vllm111/113/121, sched121/118, bytes116, s32_118, reservation.json) + jsd126.py.
export E126V=/SSD/actquant_rloop/E-0126/p3/vcode A126=/SSD/actquant_rloop/E-0126
export E67=/SSD/actquant_rloop/E-0067; [ -d $E67 ] || export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067   # gs15 has no /SSD/actquant_rloop/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E126V:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
