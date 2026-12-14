# E-0128 gs15 env (= E-0124 env124v.sh + env124g.sh with E-0128 paths): vllm 0.35 venv, E-0128 code first, then e108 code.
export E128C=/SSD/actquant_rloop/E-0128/code X128=/SSD/actquant_rloop/E-0128
export E67=/SSD/actquant_rloop/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E128C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0128/vllm_cache
