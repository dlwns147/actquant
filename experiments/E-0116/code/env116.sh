# E-0116: vLLM venv (vllm 0.35.0) + E-0116 code first, then E-0113 code (vllm113, bytes113; imported, unchanged), E-0111 code (vllm111), e108 code.
export X116=/SSD/actquant_rloop/E-0116 E116C=/SSD/actquant_rloop/E-0116/code
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E116C:/SSD/actquant_rloop/E-0113/code:/SSD/actquant_rloop/E-0111/code:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0116/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0116/vllm_cache
