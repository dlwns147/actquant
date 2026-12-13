# E-0119 vLLM env (= E-0111 env111.sh with the E-0119 code copy first): vllm 0.35 venv, A0 generation only.
export E119C=/SSD/actquant_rloop/E-0119/code X119=/SSD/actquant_rloop/E-0119
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E119C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0119/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0119/vllm_cache
