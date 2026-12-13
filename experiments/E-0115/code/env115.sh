# E-0115: E-0113 env (vllm 0.35 venv) + E-0115 code first.
export E115C=/SSD/actquant_rloop/E-0115/code X115=/SSD/actquant_rloop/E-0115
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E115C:/SSD/actquant_rloop/E-0113/code:/SSD/actquant_rloop/E-0111/code:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0115/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0115/vllm_cache
