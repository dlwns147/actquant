# E-0125 env (gs15 aqrl_main or Slurm image): vllm 0.35 venv, E-0125 code first, then e108 code (gdn98k, state98f for the OLD path). = E-0121 env121v.sh + env121g.sh with E-0125 paths.
export E125C=/SSD/actquant_rloop/E-0125/code X125=/SSD/actquant_rloop/E-0125
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E125C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0125/vllm_cache TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0125/triton_cache
