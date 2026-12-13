# E-0119 HF env (= E-0117 env117.sh): aqrl_main system python (transformers 5.26, torch 2.11) + E-0119 code.
export X119=/SSD/actquant_rloop/E-0119 E119C=/SSD/actquant_rloop/E-0119/code
export PYTHONPATH=$E119C HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 USE_HUB_KERNELS=NO
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0119/triton
