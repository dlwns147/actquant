# E-0120 HF env (= E-0119 env119.sh): aqrl_main system python (transformers 5.26, torch 2.11) + E-0120 code + scorer paths.
export X120=/SSD/actquant_rloop/E-0120 E120C=/SSD/actquant_rloop/E-0120/code
W=/SSD/actquant_rloop/work/rloop/experiments
export PYTHONPATH=$E120C:$W/E-0087/code:$W/E-0074/code:$W/E-0068/code HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 USE_HUB_KERNELS=NO
export TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0120/triton HF_DATASETS_OFFLINE=1
