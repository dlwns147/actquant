# E-0120 vLLM env (= E-0119 env119v.sh): vllm 0.35 venv, PK screen generation only (gen120 = run111b copy, vllm111 copy).
export E120C=/SSD/actquant_rloop/E-0120/code X120=/SSD/actquant_rloop/E-0120
export E67=/SSD/actquant_rloop/work/rloop/experiments/E-0067
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E120C:/SSD/actquant_rloop/work/e108_code/code
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0120/triton VLLM_CACHE_ROOT=/SSD/actquant_rloop/E-0120/vllm_cache
