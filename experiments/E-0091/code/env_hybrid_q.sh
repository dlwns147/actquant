# E-0091 hybrid W4 arms env = env_hybrid6 + E-0093 step-13 settings (awqclipstd weights, packed W4 file).
source /SSD/actquant_rloop/work/rloop/experiments/E-0091/code/env_hybrid6.sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8 QW=/SSD/huggingface/actquant_E-0095/qweights/q35_4b/w4-awqclipstd W4Q=/SSD/huggingface/actquant_E-0093/w4-awqclipstd-packed.safetensors TRITON_CACHE_DIR=/SSD/actquant_rloop/E-0091/triton
