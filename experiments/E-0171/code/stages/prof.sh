source /SSD/actquant_rloop/E-0171/code/env171e.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0171/out; python3 -u /SSD/actquant_rloop/E-0171/code/prof171.py ${OUTN:-prof_base.json} 256 20 > ${OUTN:-prof_base}.log 2>&1
