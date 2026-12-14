# E-0128 p3b accuracy env = E-0125 env125.sh with code dir code125 (copy of E-0125/code) and E-0128 caches.
export E125C=/SSD/actquant_rloop/E-0128/code125 X125=/SSD/actquant_rloop/E-0128
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E125C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0128/vllm_cache
