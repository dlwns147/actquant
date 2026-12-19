# prof.sh : ENGDIR=eng|eng_orig E171_OPT=0|1 OUTN=name
source /SSD/actquant_rloop/E-0171/code/env171x.sh
[ "$E171_OPT" = 1 ] && source /SSD/actquant_rloop/E-0171/code/dx_env.sh
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} E126_S=1 E126_AUTO=$X159/auto159.json:auto_max
cd /SSD/actquant_rloop/E-0171/out; python3 -u /SSD/actquant_rloop/E-0171/code/prof171.py ${OUTN:-prof_base}.json 256 20 > ${OUTN:-prof_base}.log 2>&1; tail -12 ${OUTN:-prof_base}.log
