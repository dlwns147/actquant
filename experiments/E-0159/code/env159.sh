# E-0159 vLLM env (= E-0128 env128a.sh with own caches). W3 = patched packed/3-bit files; c52 = fq125 with width 3.
export X159=/SSD/actquant_rloop/E-0159
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$X159/code:$X159/c52:$X159/c125:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$X159/vllm_cache
