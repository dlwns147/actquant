# E-0127 vLLM env (= E-0121 env121v.sh with E-0127 paths + StateQuant src for statecodecs.fit_codes).
export E127C=/SSD/actquant_rloop/E-0127/code X127=/SSD/actquant_rloop/E-0127
export E67=/SSD/actquant_rloop/E-0067
export SQ=/SSD/actquant_rloop/E-0054/StateQuant
export PATH=/SSD/actquant_rloop/venvs/vllm/bin:$PATH VIRTUAL_ENV=/SSD/actquant_rloop/venvs/vllm
export PYTHONPATH=$E127C:/SSD/actquant_rloop/work/e108_code/code:$SQ/src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE=0 PYTHONUNBUFFERED=1
